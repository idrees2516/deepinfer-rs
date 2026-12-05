//! The Strata model catalog, generically parsed — so **a family
//! Strata adds tomorrow parses without a code change here**: the
//! catalog is data, not code, on their side too (the Terminal loads
//! setup.py's tables; the desktop app reads them through
//! `tools/strata_mcp.py`; the fingerprints JSON is what `strata
//! scan` identifies folders by).
//!
//! Two schemas, both read out of `terminal/data/` of the v0.2.28
//! tree and pinned by tests against fixtures extracted from it:
//!
//! * **`gguf_fingerprints.json`** — `"family/model"` → the build's
//!   fingerprint: the `arch`, the tensor count, the total `bytes`,
//!   the per-quant `expert_bytes` breakdown (a pack mixes formats
//!   per layer), `experts_bpw` / `bpw`, the exact `files` list and
//!   the `repo` it came from. The `strata scan` decision: a folder
//!   that holds every file of one fingerprint is that build, one
//!   that misses files names them, anything else is the person's
//!   own build.
//! * **`<family>-sources.json`** — the download sources: `note`,
//!   **`released`** (the release switch: `true` = the family is in
//!   every model list and these sources are used in order; `false`
//!   = not published, offered only for files on the disk, a source
//!   set by hand, or the family's `STRATA_*_SHOW=1`) and the
//!   `sources` themselves (`kind: http` / `http-parts`, a `base`
//!   URL).
//!
//! [`scan_folder`] mirrors the core of `strata scan` /
//! `strata_control/model_scan.py`: for a folder's `.gguf` / `.strata`
//! files, the builds it holds (found + missing files, `can_start`,
//! the download still needed) and the files no build claims.

use std::collections::BTreeMap;
use std::path::Path;

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};

/// One catalog build: the fingerprint of one family + model (pack)
/// combination.
#[derive(Debug, Clone, PartialEq)]
pub struct Fingerprint {
    /// The `general.architecture` of the build's GGUFs.
    pub arch: String,
    /// The tensor count.
    pub tensors: u64,
    /// The total bytes of the build's files.
    pub bytes: u64,
    /// Expert-weight bytes per quant format in the pack (a pack
    /// mixes formats layer by layer).
    pub expert_bytes: BTreeMap<String, u64>,
    /// Effective bits per expert weight.
    pub experts_bpw: Option<f64>,
    /// Effective bits per weight overall.
    pub bpw: Option<f64>,
    /// The exact file names (paths relative to the folder).
    pub files: Vec<String>,
    /// The repository the sources download from.
    pub repo: String,
}

/// The parsed `gguf_fingerprints.json`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Fingerprints {
    builds: BTreeMap<String, Fingerprint>,
}

impl Fingerprints {
    /// Parses the fingerprints JSON (every entry; unknown keys are
    /// ignored, unknown `arch` strings pass through — a family we
    /// do not know yet is still identified).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed JSON or a build entry
    /// that is not the schema's object.
    pub fn parse(text: &str) -> Result<Fingerprints> {
        let root = Json::parse(text)?;
        let Json::Obj(entries) = root else {
            return Err(Error::invalid(
                "gguf_fingerprints.json must be an object of family/model entries",
            ));
        };
        let mut builds = BTreeMap::new();
        for (key, value) in entries {
            // `_roles` and friends are the file's own meta tables, not
            // family/model builds (the v0.2.28 file carries one).
            if key.starts_with('_') {
                continue;
            }
            let Json::Obj(pairs) = value else {
                return Err(Error::invalid(format!(
                    "fingerprint {key:?} is not an object"
                )));
            };
            let get_str = |name: &str| -> Result<String> {
                pairs
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| match v {
                        Json::Str(s) => Ok(s.clone()),
                        other => Err(Error::invalid(format!(
                            "fingerprint {key:?} field {name:?} is not a string ({other:?})"
                        ))),
                    })
                    .transpose()
                    .map(|o| o.unwrap_or_default())
            };
            let get_u64 = |name: &str| -> Result<u64> {
                pairs
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| match v {
                        Json::U64(n) => Ok(*n),
                        Json::F64(n) if *n >= 0.0 => Ok(*n as u64),
                        other => Err(Error::invalid(format!(
                            "fingerprint {key:?} field {name:?} is not a number ({other:?})"
                        ))),
                    })
                    .transpose()
                    .map(|o| o.unwrap_or(0))
            };
            let get_f64 = |name: &str| -> Result<f64> {
                pairs
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| match v {
                        Json::U64(n) => Ok(*n as f64),
                        Json::I64(n) => Ok(*n as f64),
                        Json::F64(n) => Ok(*n),
                        other => Err(Error::invalid(format!(
                            "fingerprint {key:?} field {name:?} is not a number ({other:?})"
                        ))),
                    })
                    .transpose()
                    .map(|o| o.unwrap_or(0.0))
            };
            let mut expert_bytes = BTreeMap::new();
            if let Some((_, Json::Obj(per_quant))) = pairs.iter().find(|(k, _)| k == "expert_bytes")
            {
                for (q, b) in per_quant {
                    let bytes = match b {
                        Json::U64(n) => *n,
                        Json::F64(n) => *n as u64,
                        other => {
                            return Err(Error::invalid(format!(
                            "fingerprint {key:?} expert_bytes[{q:?}] is not a number ({other:?})"
                        )))
                        }
                    };
                    expert_bytes.insert(q.clone(), bytes);
                }
            }
            let mut files = Vec::new();
            if let Some((_, Json::Arr(list))) = pairs.iter().find(|(k, _)| k == "files") {
                for f in list {
                    match f {
                        Json::Str(s) => files.push(s.clone()),
                        other => {
                            return Err(Error::invalid(format!(
                                "fingerprint {key:?} files hold a non-string ({other:?})"
                            )))
                        }
                    }
                }
            }
            let build = Fingerprint {
                arch: get_str("arch")?,
                tensors: get_u64("tensors")?,
                bytes: get_u64("bytes")?,
                expert_bytes,
                experts_bpw: get_f64("experts_bpw").ok(),
                bpw: get_f64("bpw").ok(),
                files,
                repo: get_str("repo")?,
            };
            builds.insert(key.clone(), build);
        }
        Ok(Fingerprints { builds })
    }

    /// One build by its `"family/model"` key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Fingerprint> {
        self.builds.get(key)
    }

    /// Every build key, sorted.
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.builds.keys().cloned().collect()
    }
}

/// One download source of a family.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    /// `http` (one file per URL) or `http-parts` (a sharded file
    /// under one base).
    pub kind: String,
    /// The base URL the file names resolve under.
    pub base: String,
}

/// The parsed `<family>-sources.json` (the download sources with
/// the release switch).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FamilySources {
    /// The note (their own words; carried for diagnostics).
    pub note: String,
    /// **The release switch**: `true` = the family is in every
    /// model list and the sources are used in order; `false` = not
    /// published, offered only for files on the disk, a source set
    /// by hand, or the family's `STRATA_*_SHOW=1`.
    pub released: bool,
    /// The sources, in order.
    pub sources: Vec<Source>,
}

impl FamilySources {
    /// Parses a sources JSON.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed JSON or a source entry
    /// that is not the schema's object.
    pub fn parse(text: &str) -> Result<FamilySources> {
        let root = Json::parse(text)?;
        let Json::Obj(pairs) = root else {
            return Err(Error::invalid("a sources file must be an object"));
        };
        let mut out = FamilySources::default();
        for (key, value) in pairs {
            match key.as_str() {
                "note" => {
                    if let Json::Str(s) = value {
                        out.note = s;
                    }
                }
                "released" => {
                    if let Json::Bool(b) = value {
                        out.released = b;
                    }
                }
                "sources" => {
                    let Json::Arr(list) = value else {
                        return Err(Error::invalid("sources must be an array"));
                    };
                    for s in list {
                        let Json::Obj(fields) = s else {
                            return Err(Error::invalid("a source is not an object"));
                        };
                        let mut kind = String::new();
                        let mut base = String::new();
                        for (k, v) in fields {
                            match (k.as_str(), v) {
                                ("kind", Json::Str(s)) => kind = s.clone(),
                                ("base", Json::Str(s)) => base = s.clone(),
                                _ => {}
                            }
                        }
                        ensure!(
                            !base.is_empty(),
                            InvalidArgument,
                            "a source carries no base URL"
                        );
                        out.sources.push(Source { kind, base });
                    }
                }
                _ => {}
            }
        }
        Ok(out)
    }
}

/// One file a scan found (or misses).
#[derive(Debug, Clone, PartialEq)]
pub struct ScannedFile {
    /// The role the file plays (`model`, `draft`, `vision`, `loop`,
    /// `other`).
    pub role: String,
    /// The file name (relative to the folder).
    pub name: String,
    /// The byte size (`None` for a missing file).
    pub bytes: Option<u64>,
    /// `size` (the total matched the fingerprint), `not_pinned` (an
    /// own build), or `missing`.
    pub verified: &'static str,
}

/// One build a scan identified in a folder.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanBuild {
    /// The build key (`family/model`) or a label for an own build.
    pub key: String,
    /// The files found.
    pub files: Vec<ScannedFile>,
    /// The files still missing (with their roles).
    pub missing: Vec<ScannedFile>,
    /// Whether the folder holds everything the build needs.
    pub can_start: bool,
    /// GB still to download for the missing files (`0.0` when
    /// nothing is missing; the fingerprint carries the build total,
    /// not per-file sizes, so a partial download's remainder is not
    /// computable from the catalog alone).
    pub download_gb: f64,
    /// The person's own build (no fingerprint claims it).
    pub custom: bool,
}

/// The result of scanning a folder (the `strata scan` core
/// decision).
#[derive(Debug, Clone, PartialEq)]
pub struct ScanResult {
    /// The builds the folder's files make up.
    pub builds: Vec<ScanBuild>,
    /// The files no fingerprint claims.
    pub other: Vec<ScannedFile>,
}

/// Scans a folder listing (names + byte sizes — the caller walks
/// the directory; this mirrors the pure decision core of
/// `model_scan.py`, no I/O here) against the fingerprints.
///
/// A folder **is** a build when it holds every file of that build's
/// fingerprint (by name); the missing ones are named; a `.gguf` /
/// `.strata` file no fingerprint claims is the person's own build
/// (`custom`, never a failure — the release notes' "Use model
/// files I have").
#[must_use]
pub fn scan_folder(files: &[(String, u64)], fingerprints: &Fingerprints) -> ScanResult {
    // Fingerprints name files with their quant-subdir prefix
    // ("Q2_0/<model>-00001-of-00002.gguf"); a folder listing may
    // carry that path or just the basename (the same files dropped
    // into one folder). Exact name first, basename second.
    let by_name: BTreeMap<&str, u64> = files.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let find = |name: &str| -> Option<u64> {
        by_name.get(name).copied().or_else(|| {
            let base = name.rsplit('/').next().unwrap_or(name);
            by_name.get(base).copied()
        })
    };
    let mut claimed: Vec<String> = Vec::new();
    let mut builds = Vec::new();
    for (key, fp) in &fingerprints.builds {
        // A build is present at all when the folder holds at least
        // one of its files (a half-downloaded build still names its
        // missing files).
        let present = fp.files.iter().any(|f| find(f).is_some());
        if !present {
            continue;
        }
        let mut found = Vec::new();
        let mut missing = Vec::new();
        let mut have_bytes = 0u64;
        for f in &fp.files {
            match find(f) {
                Some(bytes) => {
                    have_bytes += bytes;
                    found.push(ScannedFile {
                        role: "model".to_string(),
                        name: f.clone(),
                        bytes: Some(bytes),
                        verified: "not_pinned",
                    });
                    claimed.push(f.clone());
                }
                None => missing.push(ScannedFile {
                    role: "model".to_string(),
                    name: f.clone(),
                    bytes: None,
                    verified: "missing",
                }),
            }
        }
        // Every file of the fingerprint in place: the size check
        // says whether it is the published build.
        let complete = found.len() == fp.files.len();
        if complete {
            for f in &mut found {
                if have_bytes == fp.bytes {
                    f.verified = "size";
                }
            }
        }
        builds.push(ScanBuild {
            key: key.clone(),
            files: found,
            missing,
            can_start: complete,
            download_gb: 0.0,
            custom: false,
        });
    }
    let other: Vec<ScannedFile> = files
        .iter()
        .filter(|(n, _)| !claimed.iter().any(|c| c == n))
        .map(|(n, b)| {
            let role = if n.ends_with(".strata") || n.ends_with(".gguf") {
                "model"
            } else {
                "other"
            };
            ScannedFile {
                role: role.to_string(),
                name: n.clone(),
                bytes: Some(*b),
                verified: "not_pinned",
            }
        })
        .collect();
    // An own build: .gguf / .strata files no fingerprint claims.
    let has_model_files = other.iter().any(|f| f.role == "model");
    if has_model_files {
        let model_files: Vec<ScannedFile> = other
            .iter()
            .filter(|f| f.role == "model")
            .cloned()
            .collect();
        builds.push(ScanBuild {
            key: "custom".to_string(),
            files: model_files.clone(),
            missing: Vec::new(),
            can_start: true,
            download_gb: 0.0,
            custom: true,
        });
    }
    ScanResult { builds, other }
}

/// Reads a directory listing for [`scan_folder`]: the `.gguf` /
/// `.strata` (and the MTP / Vision / Loop companions) files with
/// their sizes.
///
/// # Errors
/// [`Error::Io`] when the folder cannot be read.
pub fn list_model_dir(dir: impl AsRef<Path>) -> Result<Vec<(String, u64)>> {
    let dir = dir.as_ref();
    let mut out = Vec::new();
    let entries =
        std::fs::read_dir(dir).map_err(|e| Error::Io(format!("read {}: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| Error::Io(format!("read {}: {e}", dir.display())))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !(name.ends_with(".gguf") || name.ends_with(".strata") || name.ends_with(".safetensors"))
        {
            continue;
        }
        let len = entry
            .metadata()
            .map_err(|e| Error::Io(format!("stat {dir:?}/{name}: {e}")))?
            .len();
        out.push((name, len));
    }
    out.sort();
    Ok(out)
}
