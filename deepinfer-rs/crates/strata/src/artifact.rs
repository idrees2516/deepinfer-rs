//! The `.strata` v1.x container reader — the port of Strata's own
//! `StrataFileReader` (`engine/src/artifact/strata_reader.cpp` +
//! `strata_layout.hpp`), the artifact format of the native families
//! (Hy4-Flash SQ-64/96/128, Inkling 2 Mini, Ling-3.2-Air, the
//! Qwen4-35B-A3B Compact/Balanced/Ultra tiers, MTP and Vision
//! shards):
//!
//! * a 4 KiB **header frame** first: the `STRATA\0\1` magic, `flags`
//!   (the low byte is the format minor version), the `profile`
//!   (Tiered / Unified / EngramShard / VisionShard), `num_sections`
//!   (always 6), the **section table** (6 × 64-byte entries:
//!   file offset, byte length, sha256, section id, flags), and the
//!   32-byte engram shard sha;
//! * **two layouts, decided by evidence**: the original 4 KiB
//!   layout (table at `0x10`, sections 4 KiB aligned) and the 16 KiB
//!   layout of the later files (table at `0x20`, a `tile_layout_id`
//!   at `0x10`, sections 16 KiB aligned, Section 3 padded). Nothing
//!   in a file names its layout, so the reader probes both tables
//!   against what a real table must satisfy (every section id
//!   equals its index, every non-empty section is aligned, lies
//!   inside the file and overlaps nothing) — a header that satisfies
//!   both is refused as ambiguous, one that satisfies neither is
//!   refused with the reason, and the old-looking rule stays as the
//!   4 KiB fallback so a torn old file still opens and fails later
//!   where it is short;
//! * **Section 0** is the manifest — a zstd-compressed JSON frame.
//!   This reader exposes its bytes ([`StrataFile::manifest_bytes`])
//!   and its zstd framing, but does not decompress it (a pure-Rust
//!   zstd decoder is the documented follow-up lane); the family is
//!   still identified from the profile and the file set;
//! * **Section 3** is the expert directory: 32-byte
//!   [`ExpertEntry`] rows (expert id, gate/up + down codec ids,
//!   cluster, body span) followed, when the section's flag bit 0 is
//!   set, by the v1.1 `vram_load_order` table (u16 per expert);
//! * **Section 4** holds the expert bodies — GGUF_RAW bodies start
//!   with the 32-byte [`GgufExpertHeader`]
//!   ([`crate::quant::GgufExpertHeader`]).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use deepinfer_core::{ensure, Error, Result};

/// The 4 KiB page size of the original layout.
pub const PAGE_4K: u64 = 4096;
/// The 16 KiB page size of the re-adjusted layout.
pub const PAGE_16K: u64 = 16_384;
/// Where the section table starts in the 4 KiB layout.
pub const TABLE_OFFSET_4K: u64 = 0x10;
/// Where the section table starts in the 16 KiB layout.
pub const TABLE_OFFSET_16K: u64 = 0x20;
/// The number of sections (always 6).
pub const NUM_SECTIONS: usize = 6;
/// One section-table entry (`sizeof(StrataSectionEntry)`).
pub const SECTION_ENTRY_BYTES: u64 = 64;
/// One expert-directory row (`sizeof(StrataExpertEntry)`).
pub const EXPERT_ENTRY_BYTES: u64 = 32;
/// The v1.1 vram order table adds 2 bytes per expert.
pub const EXPERT_VRAM_BYTES: u64 = 2;
/// The `STRATA\0\x01` magic.
pub const MAGIC: [u8; 8] = [b'S', b'T', b'R', b'A', b'T', b'A', 0x00, 0x01];

/// The section ids.
pub mod section {
    /// The zstd-compressed manifest JSON.
    pub const MANIFEST: u32 = 0;
    /// The expert directory (+ optional vram load order).
    pub const EXPERTS: u32 = 3;
    /// The expert bodies.
    pub const BODIES: u32 = 4;
}

/// Which one of the two header layouts a file uses
/// (`StrataLayout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataLayout {
    /// Table at `0x10`, sections 4 KiB aligned, Section 3 exactly as
    /// long as its entries (every file up to 0.2.22).
    Page4K,
    /// Table at `0x20`, sections 16 KiB aligned, Section 3 padded
    /// to 16 KiB (the later files).
    Page16K,
}

impl StrataLayout {
    /// The page size (the alignment of the sections).
    #[must_use]
    pub fn page(self) -> u64 {
        match self {
            StrataLayout::Page4K => PAGE_4K,
            StrataLayout::Page16K => PAGE_16K,
        }
    }

    /// The table offset.
    #[must_use]
    pub fn table_offset(self) -> u64 {
        match self {
            StrataLayout::Page4K => TABLE_OFFSET_4K,
            StrataLayout::Page16K => TABLE_OFFSET_16K,
        }
    }
}

/// The artifact profile (`StrataProfile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum StrataProfile {
    /// The tiered (SSD / RAM / VRAM) profile.
    Tiered = 0,
    /// The unified-memory profile.
    Unified = 1,
    /// An engram shard.
    EngramShard = 2,
    /// The Inkling vision shard.
    VisionShard = 3,
}

impl StrataProfile {
    /// The profile for an id (anything else is an error).
    #[must_use]
    pub fn from_id(id: u16) -> Option<StrataProfile> {
        Some(match id {
            0 => StrataProfile::Tiered,
            1 => StrataProfile::Unified,
            2 => StrataProfile::EngramShard,
            3 => StrataProfile::VisionShard,
            _ => return None,
        })
    }
}

/// One section-table entry (`StrataSectionEntry`): where the section
/// sits, how long it is, its integrity sha, its id and flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionEntry {
    /// Absolute file offset (page aligned, at or after the frame).
    pub file_offset: u64,
    /// Length in bytes (0 = the section is empty).
    pub byte_length: u64,
    /// sha256 of the section contents.
    pub sha256: [u8; 32],
    /// Must equal the section index.
    pub section_id: u32,
    /// Bit 0 of Section 3's flags = the vram load order table is
    /// present.
    pub flags: u32,
}

/// One expert-directory row (`StrataExpertEntry`): one expert of
/// one MoE layer, its codecs and its body span inside Section 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertEntry {
    /// The expert's id (`oe_layer * n_experts + rank` ordering is
    /// the reader's convention for the index in the directory).
    pub expert_id: u16,
    /// The [`crate::quant::SkCode`] id of the gate/up body.
    pub gu_code_id: u8,
    /// The [`crate::quant::SkCode`] id of the down body.
    pub dn_code_id: u8,
    /// The expert's cluster.
    pub cluster_id: u16,
    /// Entry flags.
    pub flags: u16,
    /// The body's offset inside Section 4.
    pub body_offset: u64,
    /// The body's length in bytes.
    pub body_bytes: u32,
    /// The down projection's offset inside the body (0 = one body).
    pub dn_offset: u32,
    /// Two auxiliary offsets (the paired-2-row layout's halves).
    pub aux_offsets: [u32; 2],
}

/// The parsed header of a `.strata` file.
#[derive(Debug, Clone)]
pub struct StrataHeader {
    /// The file's flags; the low byte is the format minor version.
    pub flags: u32,
    /// The artifact profile.
    pub profile: StrataProfile,
    /// The section table (6 entries, ids equal their indexes).
    pub sections: Vec<SectionEntry>,
    /// The layout the evidence picked.
    pub layout: StrataLayout,
    /// The `tile_layout_id` (16 KiB layout only; recorded, not
    /// interpreted).
    pub tile_layout_id: u16,
    /// The engram shard sha (the 32 bytes after the table).
    pub engram_shard_sha256: [u8; 32],
}

impl StrataHeader {
    /// The format minor version (`flags & 0xFF`).
    #[must_use]
    pub fn format_minor(&self) -> u8 {
        (self.flags & 0xff) as u8
    }

    /// One section by id.
    #[must_use]
    pub fn section(&self, id: u32) -> &SectionEntry {
        &self.sections[id as usize]
    }

    /// Whether Section 3's flag bit 0 is set (the vram load order
    /// table follows the directory rows).
    #[must_use]
    pub fn has_vram_order(&self) -> bool {
        self.section(section::EXPERTS).flags & 1 != 0
    }

    /// Whether this is a vision shard (the header profile says so).
    #[must_use]
    pub fn is_vision_shard(&self) -> bool {
        self.profile == StrataProfile::VisionShard
    }
}

/// A parsed `.strata` file: header + expert directory (+ the section
/// reader). Tensor bodies are read on demand, bounded.
#[derive(Debug)]
pub struct StrataFile {
    path: PathBuf,
    file_len: u64,
    header: StrataHeader,
    experts: Vec<ExpertEntry>,
    vram_load_order: Vec<u16>,
    manifest: Option<Vec<u8>>,
}

impl StrataFile {
    /// Opens and parses `path` (header frame, expert directory;
    /// Section 0's raw bytes are kept).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on any malformed frame — short
    /// frame, bad magic, wrong `num_sections`, an ambiguous or
    /// impossible section table, an unknown profile — each named.
    pub fn open(path: impl AsRef<Path>) -> Result<StrataFile> {
        let path = path.as_ref();
        let mut f =
            File::open(path).map_err(|e| Error::Io(format!("open {}: {e}", path.display())))?;
        let file_len = f
            .metadata()
            .map_err(|e| Error::Io(format!("stat {}: {e}", path.display())))?
            .len();
        let mut frame = vec![0u8; PAGE_4K as usize];
        read_at(&mut f, 0, &mut frame)
            .map_err(|e| Error::Io(format!("short read on the .strata 4 KiB header frame: {e}")))?;
        let header = parse_header_frame(&frame, file_len)?;

        let manifest = if header.section(section::MANIFEST).byte_length > 0 {
            Some(read_section(&mut f, file_len, &header, section::MANIFEST)?)
        } else {
            None
        };

        let (experts, vram_load_order) = if header.section(section::EXPERTS).byte_length > 0 {
            let s3 = read_section(&mut f, file_len, &header, section::EXPERTS)?;
            parse_expert_directory(&header, &s3)?
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(StrataFile {
            path: path.to_path_buf(),
            file_len,
            header,
            experts,
            vram_load_order,
            manifest,
        })
    }

    /// The parsed header.
    #[must_use]
    pub fn header(&self) -> &StrataHeader {
        &self.header
    }

    /// The expert directory (Section 3 rows).
    #[must_use]
    pub fn experts(&self) -> &[ExpertEntry] {
        &self.experts
    }

    /// The v1.1 vram load order table (empty unless Section 3's flag
    /// bit 0 is set).
    #[must_use]
    pub fn vram_load_order(&self) -> &[u16] {
        &self.vram_load_order
    }

    /// Section 0's raw bytes (the zstd-compressed manifest frame;
    /// see [`StrataFile::manifest_is_zstd`] — the reader does not
    /// decompress it).
    #[must_use]
    pub fn manifest_bytes(&self) -> Option<&[u8]> {
        self.manifest.as_deref()
    }

    /// Whether the manifest carries a zstd frame (magic
    /// `28 B5 2F FD`).
    #[must_use]
    pub fn manifest_is_zstd(&self) -> bool {
        self.manifest
            .as_ref()
            .is_some_and(|m| m.len() >= 4 && m[..4] == [0x28, 0xb5, 0x2f, 0xfd])
    }

    /// The file's total length.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// The path this file was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads one expert's body out of Section 4 (bounded by the
    /// directory row; the row's `body_bytes` is trusted only up to
    /// the section's bounds).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on out-of-range rows; [`Error::Io`]
    /// on read failure.
    pub fn read_expert_body(&self, dir_index: usize, max: u64) -> Result<Vec<u8>> {
        ensure!(
            dir_index < self.experts.len(),
            InvalidArgument,
            "expert directory index {dir_index} of {}",
            self.experts.len()
        );
        let e = &self.experts[dir_index];
        let s4 = self.header.section(section::BODIES);
        ensure!(
            s4.byte_length > 0,
            InvalidArgument,
            "this file carries no expert bodies (Section 4 is empty)"
        );
        let body_end = e
            .body_offset
            .checked_add(u64::from(e.body_bytes))
            .ok_or_else(|| Error::invalid("expert body span overflows"))?;
        ensure!(
            body_end <= s4.byte_length,
            InvalidArgument,
            "expert {dir_index}'s body ends past Section 4 ({body_end} > {})",
            s4.byte_length
        );
        ensure!(
            u64::from(e.body_bytes) <= max,
            InvalidArgument,
            "expert {dir_index}'s body is {} bytes (cap {max})",
            e.body_bytes
        );
        let mut f = File::open(&self.path)
            .map_err(|e| Error::Io(format!("open {}: {e}", self.path.display())))?;
        let mut buf = vec![0u8; e.body_bytes as usize];
        read_at(&mut f, s4.file_offset + e.body_offset, &mut buf)
            .map_err(|e| Error::Io(format!("read expert body: {e}")))?;
        Ok(buf)
    }
}

/// Parses the 4 KiB header frame (the port of
/// `strata_parse_header_frame`).
///
/// # Errors
/// [`Error::InvalidArgument`] naming the failure.
pub fn parse_header_frame(frame: &[u8], file_size: u64) -> Result<StrataHeader> {
    let need = (TABLE_OFFSET_16K + NUM_SECTIONS as u64 * SECTION_ENTRY_BYTES + 32) as usize;
    ensure!(
        frame.len() >= need,
        InvalidArgument,
        "short .strata header frame ({} of {need} bytes)",
        frame.len()
    );
    ensure!(
        frame[..8] == MAGIC,
        InvalidArgument,
        "invalid .strata magic (expected STRATA\\0\\x01)"
    );
    let flags = le_u32(frame, 8);
    let profile = StrataProfile::from_id(le_u16(frame, 12))
        .ok_or_else(|| Error::invalid(format!("unknown .strata profile {}", le_u16(frame, 12))))?;
    let num_sections = le_u16(frame, 14);
    ensure!(
        u32::from(num_sections) as usize == NUM_SECTIONS,
        InvalidArgument,
        "unexpected .strata num_sections: {num_sections}"
    );

    let a = probe_table(frame, TABLE_OFFSET_4K, PAGE_4K, file_size);
    let b = probe_table(frame, TABLE_OFFSET_16K, PAGE_16K, file_size);
    let (pick, layout) = if a.strict() && b.strict() {
        return Err(Error::invalid(
            "ambiguous .strata header: the section table reads as both the 4 KiB layout (at 0x10) \
             and the 16 KiB layout (at 0x20)",
        ));
    } else if b.strict() {
        (b, StrataLayout::Page16K)
    } else if a.aligned && a.ids && a.any_section {
        // The old rule (4 KiB aligned, ids in order, at least one
        // section): a torn or foreign 16 KiB header read at 0x10
        // comes out as empty sections and must not pass as an old
        // file with nothing in it.
        (a, StrataLayout::Page4K)
    } else {
        let why = |p: &Probe| {
            if p.why.is_empty() {
                "no section has any bytes".to_string()
            } else {
                p.why.clone()
            }
        };
        return Err(Error::invalid(format!(
            "invalid .strata header: the section table is neither the 4 KiB layout ({}) nor the \
             16 KiB layout ({})",
            why(&a),
            why(&b)
        )));
    };

    let table = layout.table_offset() as usize;
    let mut sections = Vec::new();
    for i in 0..NUM_SECTIONS {
        sections.push(pick.sec[i].clone());
    }
    let mut header = StrataHeader {
        flags,
        profile,
        sections,
        layout,
        tile_layout_id: 0,
        engram_shard_sha256: [0; 32],
    };
    if layout == StrataLayout::Page16K {
        header.tile_layout_id = le_u16(frame, 0x10);
    }
    let sha_at = table + NUM_SECTIONS * SECTION_ENTRY_BYTES as usize;
    header
        .engram_shard_sha256
        .copy_from_slice(&frame[sha_at..sha_at + 32]);
    Ok(header)
}

/// The evidence a section table must satisfy (`layout_detail::Probe`).
struct Probe {
    sec: Vec<SectionEntry>,
    aligned: bool,
    ids: bool,
    ranges: bool,
    any_section: bool,
    why: String,
}

impl Probe {
    fn strict(&self) -> bool {
        self.aligned && self.ids && self.ranges && self.any_section
    }
}

/// Reads the section table at `table_off` and checks it against
/// `page` (the port of `probe_table`).
fn probe_table(frame: &[u8], table_off: u64, page: u64, file_size: u64) -> Probe {
    let mut p = Probe {
        sec: Vec::new(),
        aligned: true,
        ids: true,
        ranges: true,
        any_section: false,
        why: String::new(),
    };
    let base = table_off as usize;
    let mut sec = Vec::new();
    for i in 0..NUM_SECTIONS {
        let at = base + i * SECTION_ENTRY_BYTES as usize;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&frame[at + 16..at + 48]);
        sec.push(SectionEntry {
            file_offset: le_u64(frame, at),
            byte_length: le_u64(frame, at + 8),
            sha256,
            section_id: le_u32(frame, at + 48),
            flags: le_u32(frame, at + 52),
        });
    }
    for (i, s) in sec.iter().enumerate() {
        if s.section_id != i as u32 {
            note(
                &mut p,
                Note::Ids,
                format!("entry {i} has section_id {}", s.section_id),
            );
        }
        if s.byte_length == 0 {
            continue;
        }
        p.any_section = true;
        if s.file_offset % page != 0 {
            note(
                &mut p,
                Note::Aligned,
                format!(
                    "Section {} is not {} KiB aligned (offset {})",
                    i,
                    page / 1024,
                    s.file_offset
                ),
            );
        }
        if s.file_offset < PAGE_4K
            || s.file_offset
                .checked_add(s.byte_length)
                .is_none_or(|end| end < s.file_offset)
        {
            note(
                &mut p,
                Note::Ranges,
                format!("Section {} has an impossible offset {}", i, s.file_offset),
            );
        } else if file_size != 0 && s.file_offset + s.byte_length > file_size {
            note(
                &mut p,
                Note::Ranges,
                format!(
                    "Section {} ends past the end of the file (truncated file?)",
                    i
                ),
            );
        }
    }
    if p.ranges {
        let mut nonempty: Vec<&SectionEntry> = sec.iter().filter(|s| s.byte_length != 0).collect();
        nonempty.sort_by_key(|s| s.file_offset);
        for w in nonempty.windows(2) {
            if w[1].file_offset < w[0].file_offset + w[0].byte_length {
                note(
                    &mut p,
                    Note::Ranges,
                    format!(
                        "Sections {} and {} overlap",
                        w[0].section_id, w[1].section_id
                    ),
                );
                break;
            }
        }
    }
    p.sec = sec;
    p
}

/// Which evidence flag a probe failure clears.
enum Note {
    /// `aligned`
    Aligned,
    /// `ids`
    Ids,
    /// `ranges`
    Ranges,
}

/// Records a probe failure (the flag + the first reason).
fn note(p: &mut Probe, which: Note, msg: String) {
    match which {
        Note::Aligned => p.aligned = false,
        Note::Ids => p.ids = false,
        Note::Ranges => p.ranges = false,
    }
    if p.why.is_empty() {
        p.why = msg;
    }
}

/// Parses Section 3 into the expert directory (+ the vram order
/// table when flag bit 0 is set). The 16 KiB layout's padded
/// Section 3 needs the manifest's entry count, which this reader
/// cannot decompress — such a file is refused with a named error
/// unless the length happens to divide evenly (a caller may trim
/// an all-zero tail), mirroring
/// `strata_section3_entry_count`.
fn parse_expert_directory(
    header: &StrataHeader,
    s3: &[u8],
) -> Result<(Vec<ExpertEntry>, Vec<u16>)> {
    let has_order = header.has_vram_order();
    let entry = if has_order {
        EXPERT_ENTRY_BYTES + EXPERT_VRAM_BYTES
    } else {
        EXPERT_ENTRY_BYTES
    };
    if header.layout == StrataLayout::Page16K && s3.len() as u64 % entry != 0 {
        return Err(Error::invalid(format!(
            "this is a 16 KiB-layout .strata file whose Section 3 is padded; its expert count \
             lives in the zstd manifest, which this reader does not decompress yet ({})",
            s3.len()
        )));
    }
    if s3.len() as u64 % entry != 0 {
        return Err(Error::invalid(if has_order {
            "Section 3 v1.1 byte_length not a multiple of 34 B (32 B entry + 2 B vram_load_order)"
                .to_string()
        } else {
            "Section 3 byte_length not a multiple of 32 B StrataExpertEntry".to_string()
        }));
    }
    let n = s3.len() as u64 / entry;
    let mut experts = Vec::new();
    for i in 0..n as usize {
        let at = i * entry as usize;
        experts.push(ExpertEntry {
            expert_id: le_u16(s3, at),
            gu_code_id: s3[at + 2],
            dn_code_id: s3[at + 3],
            cluster_id: le_u16(s3, at + 4),
            flags: le_u16(s3, at + 6),
            body_offset: le_u64(s3, at + 8),
            body_bytes: le_u32(s3, at + 16),
            dn_offset: le_u32(s3, at + 20),
            aux_offsets: [le_u32(s3, at + 24), le_u32(s3, at + 28)],
        });
    }
    let mut order = Vec::new();
    if has_order {
        let dir_bytes = n as usize * EXPERT_ENTRY_BYTES as usize;
        for i in 0..n as usize {
            order.push(le_u16(s3, dir_bytes + i * 2));
        }
    }
    Ok((experts, order))
}

/// Reads one section, bounds-checked.
fn read_section(f: &mut File, file_len: u64, header: &StrataHeader, id: u32) -> Result<Vec<u8>> {
    let s = header.section(id);
    let end = s
        .file_offset
        .checked_add(s.byte_length)
        .ok_or_else(|| Error::invalid(format!("Section {id} size overflows")))?;
    ensure!(
        end <= file_len,
        InvalidArgument,
        "Section {id} ends past the end of the file (truncated file?)"
    );
    let mut buf = vec![0u8; s.byte_length as usize];
    read_at(f, s.file_offset, &mut buf)
        .map_err(|e| Error::Io(format!("short read on .strata Section {id}: {e}")))?;
    Ok(buf)
}

fn read_at(f: &mut File, at: u64, buf: &mut [u8]) -> std::io::Result<()> {
    f.seek(SeekFrom::Start(at))?;
    f.read_exact(buf)
}

fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        b[at],
        b[at + 1],
        b[at + 2],
        b[at + 3],
        b[at + 4],
        b[at + 5],
        b[at + 6],
        b[at + 7],
    ])
}
