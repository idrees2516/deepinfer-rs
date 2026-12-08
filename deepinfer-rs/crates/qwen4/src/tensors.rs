//! The model's tensor directory: every `qwen4exp` tensor name resolved to
//! an absolute byte span across the GGUF shards, with the split-`engram`
//! and `--ple` table-swap contracts of the Qwen4-35B-A3B releases.
//!
//! A split quant carries the whole model in shard `00001` **except the
//! 20B-row `per_layer_token_embd` table**, which lives alone in shard
//! `00002` (the unsloth layout llama.cpp's `--ple` reads lazily). The
//! optional table override ([`TensorMap::open_with_ple_table`]) swaps in
//! another precision of the same table — and tolerates the model's own
//! table shard being absent, exactly like `--ple` does.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::gguf::{shard_paths, GgufFile};

/// One resolved tensor: which shard file holds it, its absolute byte span
/// in that file, its quant type and its GGUF shape (`ne[0]` = row length).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSpan {
    /// Index into the shard list the map was built from.
    pub shard: usize,
    /// Absolute byte offset in the shard file.
    pub start: u64,
    /// Byte length (the quant row math of the type).
    pub len: u64,
    /// The quant type id.
    pub ty: u32,
    /// GGUF dims, `dims[0]` = row length (the matmul input width).
    pub dims: [u64; 4],
    /// Dimensionality (1..=4).
    pub n_dims: u32,
}

impl TensorSpan {
    /// The row length (matmul input width, `ne[0]`).
    #[must_use]
    pub fn in_len(&self) -> u64 {
        self.dims[0]
    }
    /// The output row count (the product of `ne[1..]`).
    #[must_use]
    pub fn out_len(&self) -> u64 {
        self.dims[1..self.n_dims as usize].iter().copied().product::<u64>()
    }
    /// The rows `[row_off, row_off + n_rows)` of this tensor as their own
    /// span (used to slice per-expert rows out of `ffn_*_exps`).
    #[must_use]
    pub fn sub_rows(&self, row_off: u64, n_rows: u64) -> TensorSpan {
        let row = self.len / self.out_len();
        let mut s = self.clone();
        s.start += row_off * row;
        s.len = n_rows * row;
        s.n_dims = self.n_dims.clamp(1, 2);
        s.dims[1] = n_rows;
        s
    }
}

/// The merged multi-shard tensor directory.
#[derive(Debug, Clone)]
pub struct TensorMap {
    /// The shard files, in split order (the first is the metadata shard).
    pub shards: Vec<PathBuf>,
    spans: HashMap<String, TensorSpan>,
}

impl TensorMap {
    /// Opens the model at `path` (any shard or a single-file GGUF) and
    /// merges every shard's tensor directory. A shard that is missing from
    /// the split set is an error that names it (Strata's `gguf_split`
    /// contract).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] naming the missing shard or the malformed
    /// container; [`Error::Io`] on read failures.
    pub fn open(path: impl AsRef<Path>) -> Result<TensorMap> {
        let shards = shard_paths(path.as_ref())?;
        Self::from_shards(&shards, false)
    }

    /// Like [`TensorMap::open`], but the `per_layer_token_embd` table comes
    /// from `ple_table` (another single-file GGUF holding just the table,
    /// the `engram/*.gguf_file` layout) and the model's own table shard may
    /// be absent — llama.cpp's `--ple` contract.
    ///
    /// # Errors
    /// As [`TensorMap::open`], plus [`Error::InvalidArgument`] when the
    /// override file holds no `per_layer_token_embd.weight`.
    pub fn open_with_ple_table(path: impl AsRef<Path>, ple_table: impl AsRef<Path>) -> Result<TensorMap> {
        let shards = shard_paths(path.as_ref())?;
        let mut map = Self::from_shards(&shards, true)?;
        let g = GgufFile::open(ple_table.as_ref())?;
        let (start, len) = g.tensor_span("per_layer_token_embd.weight")?;
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| Error::invalid("the --ple table holds no per_layer_token_embd.weight"))?;
        let shard = map.shards.len();
        map.shards.push(ple_table.as_ref().to_path_buf());
        map.spans.insert(
            "per_layer_token_embd.weight".to_string(),
            TensorSpan {
                shard,
                start,
                len,
                ty: t.ty.id(),
                dims: t.dims,
                n_dims: t.n_dims,
            },
        );
        if let Some(st) = g.tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let (sstart, slen) = g.tensor_span("per_layer_token_embd.scale")?;
            map.spans.insert(
                "per_layer_token_embd.scale".to_string(),
                TensorSpan { shard, start: sstart, len: slen, ty: st.ty.id(), dims: st.dims, n_dims: st.n_dims },
            );
        }
        Ok(map)
    }

    /// Parses every shard, skipping (with a recorded note) missing later
    /// shards when `tolerate_missing_table` is set.
    fn from_shards(shards: &[PathBuf], tolerate_missing_table: bool) -> Result<TensorMap> {
        ensure!(!shards.is_empty(), InvalidArgument, "a model needs at least one GGUF shard");
        let mut spans = HashMap::new();
        for (idx, p) in shards.iter().enumerate() {
            if idx > 0 && tolerate_missing_table && !p.is_file() {
                // The `--ple` contract: the model's own table shard may be
                // gone when an override supplies the table. Any *other*
                // missing tensor will then be named at resolution time.
                continue;
            }
            let g = GgufFile::open(p)?;
            for t in &g.tensors {
                let (start, len) = g.tensor_span(&t.name)?;
                let prev = spans.insert(
                    t.name.clone(),
                    TensorSpan { shard: idx, start, len, ty: t.ty.id(), dims: t.dims, n_dims: t.n_dims },
                );
                if let Some(prev) = prev {
                    return Err(Error::invalid(format!(
                        "tensor {:?} appears in shard {} and shard {}",
                        t.name, prev.shard, idx
                    )));
                }
            }
        }
        Ok(TensorMap { shards: shards.to_vec(), spans })
    }

    /// One tensor's span, by exact GGUF name.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] naming the missing tensor.
    pub fn span(&self, name: &str) -> Result<&TensorSpan> {
        self.spans
            .get(name)
            .ok_or_else(|| Error::invalid(format!("no tensor {name:?} in the model directory")))
    }

    /// One tensor's span when present.
    #[must_use]
    pub fn opt_span(&self, name: &str) -> Option<&TensorSpan> {
        self.spans.get(name)
    }

    /// Every tensor name (unsorted).
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.spans.keys().map(String::as_str)
    }
}
