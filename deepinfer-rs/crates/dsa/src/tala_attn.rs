//! TALA readers (arXiv:2611.39694 §3.2 "Full-history memory" and
//! "Global–local memory") and the incremental per-sequence latent cache.
//!
//! The read side of the shared-base + compact-stage representation:
//! every layer execution (layer `ℓ`, recursion `r`) decodes its
//! candidate history additively (base + own stage, paper Eq. 14) and
//! attends through a single causal softmax with decoupled-RoPE
//! positional scores (`q_r · k_r`, the shared `d_p`-wide positional keys
//! of [`crate::tala`]).
//!
//! Two memory-retention policies (the paper's A.1 "Persistent KV
//! storage" / "Global–local retention"):
//!
//! * **Full-history** (default) — every layer execution keeps the stage
//!   latents of its whole causal history; the reader combines the
//!   shared base with **its own** stage at each historical position
//!   ("each recursion adds its own stage contribution at every
//!   historical position"; previous stages are not accumulated).
//! * **Global–local** (`+SWA`) — recursion 1 stores the full compressed
//!   stage history (the global branch); each later recursion keeps a
//!   trailing `w`-token window of **decoded** content keys/values plus
//!   its own positional states, and jointly attends to the first-
//!   recursion global history and its local window through one softmax
//!   — "recent token positions may appear in both sets as distinct
//!   attention candidates" (§3.2).
//!
//! The cache stores one buffer per bank (base group, stage bank,
//! positional layer, local ring): banks grow in **strict per-bank
//! position order**, which supports both write protocols of the paper —
//! the per-token decode loop (`token j`'s whole stack before
//! `j + 1`) and token-parallel prefill (`recursion r`'s whole sequence
//! before `r + 1`, layer-major position fills). Appends are
//! `O(d_B + LR·d_S + L·d_p)` per token (the per-token persistent-storage
//! terms of A.1 Eq. 22) and [`TalaCache::truncate`] is the exact
//! rollback primitive (rows are only ever dropped from the tail).
//!
//! Document-boundary note: like the crate's indexer convention, the
//! causal clip here is `j <= p_i` in absolute positions with the
//! queries as the suffix of the KV sequence (`p_i = rows - s_q + i`);
//! the paper's "both sets are restricted to the same document" is the
//! runtime varlen concern (per-document caches / packed-document
//! resets), enforced by the caller.

use deepinfer_core::math::dot;
use deepinfer_core::rope::{Rope, RopeStyle};
use deepinfer_core::{ensure, Error, Result};

use crate::tala::{
    decode_keys, decode_values, write_base, write_base_grouped, TalaConfig, TalaWeights,
    TokenContext,
};
use crate::{checked_dim, ensure_finite};

/// The memory-retention policy of a [`TalaCache`] (paper §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPolicy {
    /// Every layer execution retains the stage latents of its full
    /// causal history (the default architecture).
    FullHistory,
    /// Recursion 1 retains the full stage history; recursions `r > 1`
    /// (0-based `r >= 1`) retain `window`-token rings of decoded
    /// content K/V plus their own positional states (the `+SWA`
    /// variant).
    GlobalLocal {
        /// Local window width `w`.
        window: usize,
    },
}

/// One row of a global–local decoded ring: the absolute position plus
/// the decoded content key, value and rotated positional key (paper
/// A.1's per-window-token `(2d + d_p)` terms).
#[derive(Debug, Clone, PartialEq)]
struct LocalRow {
    pos: u32,
    /// `[kv]` decoded content key.
    k: Vec<f32>,
    /// `[kv]` decoded content value.
    v: Vec<f32>,
    /// `[d_p]` own-recursion rotated positional key.
    pos_key: Vec<f32>,
}

/// The snapshot/restore form of [`TalaCache`] — the plain-blob wire
/// codec form (the P/D seam moves exactly these buffers; the semantic
/// rebuild happens at restore, with the model configuration in hand).
///
/// `base` holds one buffer per sharing group (`[rows][d_B]` each),
/// `stages` one per stage bank, `pos` one per physical layer
/// (`[rows][d_p]`, rotated), and `local` one flat buffer per
/// global–local ring (each row `[pos, k | v | pos_key]`, the position
/// as a `u32` bit pattern in the first `f32`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TalaCacheParts {
    /// Per-group base rows: `base[g]` is `[rows][d_B]`.
    pub base: Vec<Vec<f32>>,
    /// Per-bank stage rows: full-history `L·R` banks, global–local `L`
    /// (recursion-1) banks; each `[rows][d_S]`.
    pub stages: Vec<Vec<f32>>,
    /// Per-layer rotated positional keys: `pos[ℓ]` is `[rows][d_p]`.
    pub pos: Vec<Vec<f32>>,
    /// Per-ring flat local buffers: `local[(ℓ, r >= 1)]`, each row
    /// `[1 + 2·kv + d_p]` (`pos` bit-cast, `k`, `v`, `pos_key`).
    pub local: Vec<Vec<f32>>,
}

/// The incremental per-sequence TALA latent cache.
///
/// Write protocol (per token, the paper's A.1 "Causal writers"): the
/// base row is appended first ([`TalaCache::write_token_base`] /
/// [`TalaCache::write_group_base`]), then each layer execution writes
/// its stage ([`TalaCache::write_stage`]) and, at recursion 1, the
/// shared rotated positional key ([`TalaCache::write_pos`]);
/// global–local recursions `r >= 1` (0-based) push decoded local K/V
/// rows ([`TalaCache::write_local_kv`]). Every bank fills in strict
/// position order, which makes truncate/rollback exact.
#[derive(Debug, Clone, PartialEq)]
pub struct TalaCache {
    /// Per-group base banks: `base[g]` is `[rows][d_B]` (full-stack
    /// sharing carries a single bank).
    base: Vec<Vec<f32>>,
    /// Per-bank stage rows (see [`TalaCacheParts::stages`]).
    stages: Vec<Vec<f32>>,
    /// Per-layer rotated positional keys (see [`TalaCacheParts::pos`]).
    pos: Vec<Vec<f32>>,
    /// Global–local rings: `local[ℓ·(R−1) + (r−1)]` for 0-based `r >= 1`.
    local: Vec<Vec<LocalRow>>,
    policy: MemoryPolicy,
    num_layers: usize,
    recursions: usize,
    base_dim: usize,
    stage_dim: usize,
    pos_dim: usize,
    kv: usize,
}

impl TalaCache {
    /// Creates an empty cache for a configuration.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] from the
    /// config validation (re-run here so the cache geometry is always
    /// consistent).
    pub fn new(cfg: &TalaConfig) -> Result<Self> {
        cfg.validate()?;
        let policy = match cfg.local_window {
            None => MemoryPolicy::FullHistory,
            Some(w) => MemoryPolicy::GlobalLocal { window: w },
        };
        let stage_banks = match policy {
            MemoryPolicy::FullHistory => cfg.num_layers * cfg.recursions,
            MemoryPolicy::GlobalLocal { .. } => cfg.num_layers,
        };
        Ok(TalaCache {
            base: vec![Vec::new(); cfg.num_groups()],
            stages: vec![Vec::new(); stage_banks],
            pos: vec![Vec::new(); cfg.num_layers],
            local: match policy {
                MemoryPolicy::FullHistory => Vec::new(),
                MemoryPolicy::GlobalLocal { .. } => {
                    vec![Vec::new(); cfg.num_layers * (cfg.recursions - 1)]
                }
            },
            policy,
            num_layers: cfg.num_layers,
            recursions: cfg.recursions,
            base_dim: cfg.base_dim,
            stage_dim: cfg.stage_dim,
            pos_dim: cfg.pos_dim,
            kv: cfg.num_heads * cfg.head_dim,
        })
    }

    /// The retention policy in force.
    pub fn policy(&self) -> MemoryPolicy {
        self.policy
    }

    /// Number of token rows held (the base-row count).
    pub fn rows(&self) -> usize {
        self.base.first().map(|b| b.len() / self.base_dim).unwrap_or(0)
    }

    /// The number of stage banks (per policy).
    fn stage_banks(&self) -> usize {
        self.stages.len()
    }

    /// Appends a full-stack token base row (paper Eq. 13; the
    /// configured [`BaseWriter`] variant applies — see [`write_base`]).
    ///
    /// # Errors
    /// Propagates [`write_base`]; [`Error::InvalidArgument`] when the
    /// cache is not full-stack.
    pub fn write_token_base(
        &mut self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        ctx: &TokenContext<'_>,
    ) -> Result<()> {
        ensure!(
            self.base.len() == 1,
            InvalidArgument,
            "tala cache: grouped sharing writes per-group bases \
             (write_group_base), not token bases"
        );
        let mut row = vec![0.0f32; self.base_dim];
        write_base(w, cfg, ctx, &mut row)?;
        self.base[0].extend_from_slice(&row);
        Ok(())
    }

    /// Appends one grouped base row for group `g` (paper Eq. 21), from
    /// the recursion-1 state at the group's first layer. Groups may be
    /// written in any order (each keeps its own position frontier), so
    /// the token-parallel protocol (group 0's row for every position,
    /// then group 1's, ...) works exactly like the per-token loop.
    ///
    /// # Errors
    /// Propagates [`write_base_grouped`]; [`Error::InvalidArgument`]
    /// when the cache is full-stack (use [`TalaCache::write_token_base`]).
    pub fn write_group_base(
        &mut self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        group: usize,
        h: &[f32],
    ) -> Result<()> {
        ensure!(
            self.base.len() > 1,
            InvalidArgument,
            "tala cache: full-stack sharing writes token bases \
             (write_token_base), not grouped bases"
        );
        ensure!(
            group < self.base.len(),
            OutOfRange,
            "tala cache: base group {group} beyond {} groups",
            self.base.len()
        );
        let mut row = vec![0.0f32; self.base_dim];
        write_base_grouped(w, cfg, group, h, &mut row)?;
        self.base[group].extend_from_slice(&row);
        Ok(())
    }

    /// Writes the stage row of layer execution `(layer, recursion)` at
    /// `position` (paper Eq. 10). Banks fill in strict position order:
    /// `position` must be `< rows()` (the base row exists) and equal
    /// the bank's current length — so both write protocols (per-token
    /// loops and token-parallel recursion-major fills) work.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on a bad layer/recursion/position;
    /// [`Error::InvalidArgument`] on out-of-order bank writes or a
    /// global–local cache writing a later-recursion stage (later
    /// recursions store decoded local K/V, not stage latents).
    pub fn write_stage(
        &mut self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        layer: usize,
        recursion: usize,
        position: usize,
        h: &[f32],
    ) -> Result<()> {
        let bank = self.stage_bank(layer, recursion)?;
        let rows = self.rows();
        ensure!(
            position < rows,
            OutOfRange,
            "tala stage position {position} beyond rows {rows} (base row must exist first)"
        );
        let bank_rows = self.stages[bank].len() / self.stage_dim;
        ensure!(
            position == bank_rows,
            InvalidArgument,
            "tala stage bank {bank} (layer {layer}, recursion {recursion}): position {position} \
             != bank length {bank_rows} (banks fill in strict position order)"
        );
        let mut row = vec![0.0f32; self.stage_dim];
        crate::tala::write_stage(w, cfg, layer, recursion, h, &mut row)?;
        self.stages[bank].extend_from_slice(&row);
        Ok(())
    }

    /// Writes the shared rotated positional key of `layer` at
    /// `position` (paper A.1: one `d_p`-wide state per token per
    /// physical layer, shared across recursions — written once, at
    /// recursion 1).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on bad layer/position/rope position;
    /// [`Error::InvalidArgument`] on out-of-order writes;
    /// [`Error::DimensionMismatch`] when the rope dim does not match
    /// `pos_dim`.
    pub fn write_pos(
        &mut self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        rope: &Rope,
        layer: usize,
        position: usize,
        h: &[f32],
    ) -> Result<()> {
        ensure!(
            layer < self.num_layers,
            OutOfRange,
            "tala pos layer {layer} beyond num_layers {}",
            self.num_layers
        );
        let rows = self.rows();
        ensure!(
            position < rows,
            OutOfRange,
            "tala pos position {position} beyond rows {rows} (base row must exist first)"
        );
        let bank_rows = self.pos[layer].len() / self.pos_dim;
        ensure!(
            position == bank_rows,
            InvalidArgument,
            "tala pos bank {layer}: position {position} != bank length {bank_rows} \
             (positional keys fill in strict position order)"
        );
        let mut row = vec![0.0f32; self.pos_dim];
        project_row(&mut row, &w.k_pos[layer], h, self.pos_dim, cfg.hidden);
        ensure!(
            rope.dim == self.pos_dim,
            DimensionMismatch,
            "tala pos: rope dim {} != pos_dim {}",
            rope.dim,
            self.pos_dim
        );
        let pos = [position as u32];
        rope.apply_at(&pos, &mut row, self.pos_dim, 0)?;
        self.pos[layer].extend_from_slice(&row);
        Ok(())
    }

    /// Pushes a decoded local row for global–local recursion `r >= 1`
    /// (0-based) at `position` (paper §3.2 "Global–local memory": the
    /// local branch stores decoded content keys and values and their
    /// positional states; A.1's `(2d + d_p)` per window token). The
    /// ring keeps the trailing `w` entries.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a full-history cache, a
    /// recursion-1 write, or out-of-order ring writes; propagates the
    /// decode/rope validation.
    pub fn write_local_kv(
        &mut self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        rope: &Rope,
        layer: usize,
        recursion: usize,
        position: usize,
        h: &[f32],
    ) -> Result<()> {
        let MemoryPolicy::GlobalLocal { window } = self.policy else {
            return Err(Error::invalid(
                "tala cache: local K/V rings exist only under the global-local policy",
            ));
        };
        ensure!(
            recursion >= 1,
            InvalidArgument,
            "tala cache: recursion 1 is the global branch (write stages, not local rings)"
        );
        ensure!(
            recursion < self.recursions,
            OutOfRange,
            "tala cache: recursion {recursion} beyond recursions {}",
            self.recursions
        );
        ensure!(
            layer < self.num_layers,
            OutOfRange,
            "tala local layer {layer} beyond num_layers {}",
            self.num_layers
        );
        let rows = self.rows();
        ensure!(
            position < rows,
            OutOfRange,
            "tala local position {position} beyond rows {rows} (base row must exist first)"
        );
        let ring_idx = layer * (self.recursions - 1) + (recursion - 1);
        ensure!(
            self.local[ring_idx]
                .last()
                .map(|r| r.pos as usize)
                < Some(position),
            InvalidArgument,
            "tala local ring (layer {layer}, recursion {recursion}): position {position} \
             out of order"
        );
        // The stage of this layer execution, then the additive decode
        // against the token's base row (paper Eq. 14) — all owned
        // before the ring is touched.
        let mut stage = vec![0.0f32; self.stage_dim];
        crate::tala::write_stage(w, cfg, layer, recursion, h, &mut stage)?;
        let base = self.base_row(cfg.group_of(layer), position)?.to_vec();
        let mut k = vec![0.0f32; self.kv];
        let mut v = vec![0.0f32; self.kv];
        decode_keys(w, cfg, layer, &base, &stage, &mut k)?;
        decode_values(w, cfg, layer, &base, &stage, &mut v)?;
        let mut pos_key = vec![0.0f32; self.pos_dim];
        project_row(&mut pos_key, &w.k_pos[layer], h, self.pos_dim, cfg.hidden);
        let pos = [position as u32];
        rope.apply_at(&pos, &mut pos_key, self.pos_dim, 0)?;
        let ring = &mut self.local[ring_idx];
        ring.push(LocalRow {
            pos: position as u32,
            k,
            v,
            pos_key,
        });
        if ring.len() > window {
            ring.remove(0);
        }
        Ok(())
    }

    /// The base row of `position` in group `group`.
    fn base_row(&self, group: usize, position: usize) -> Result<&[f32]> {
        ensure!(
            group < self.base.len(),
            OutOfRange,
            "tala base group {group} beyond {} groups",
            self.base.len()
        );
        let rows = self.rows();
        ensure!(
            position < rows,
            OutOfRange,
            "tala base position {position} beyond rows {rows}"
        );
        Ok(&self.base[group][position * self.base_dim..(position + 1) * self.base_dim])
    }

    /// The stage row of `(bank, position)` (the reader's own bank).
    fn stage_row(&self, bank: usize, position: usize) -> Result<&[f32]> {
        ensure!(
            bank < self.stage_banks(),
            OutOfRange,
            "tala stage bank {bank} beyond banks {}",
            self.stage_banks()
        );
        let off = position * self.stage_dim;
        ensure!(
            off + self.stage_dim <= self.stages[bank].len(),
            OutOfRange,
            "tala stage bank {bank}: position {position} beyond bank rows {}",
            self.stages[bank].len() / self.stage_dim
        );
        Ok(&self.stages[bank][off..off + self.stage_dim])
    }

    /// The rotated shared positional key of `(layer, position)`.
    fn pos_row(&self, layer: usize, position: usize) -> Result<&[f32]> {
        ensure!(
            layer < self.num_layers,
            OutOfRange,
            "tala pos layer {layer} beyond num_layers {}",
            self.num_layers
        );
        let off = position * self.pos_dim;
        ensure!(
            off + self.pos_dim <= self.pos[layer].len(),
            OutOfRange,
            "tala pos layer {layer}: position {position} beyond bank rows {}",
            self.pos[layer].len() / self.pos_dim
        );
        Ok(&self.pos[layer][off..off + self.pos_dim])
    }

    /// Maps `(layer, recursion)` (both 0-based) to the reader's stage
    /// bank.
    fn stage_bank(&self, layer: usize, recursion: usize) -> Result<usize> {
        ensure!(
            layer < self.num_layers,
            OutOfRange,
            "tala stage layer {layer} beyond num_layers {}",
            self.num_layers
        );
        ensure!(
            recursion < self.recursions,
            OutOfRange,
            "tala stage recursion {recursion} beyond recursions {}",
            self.recursions
        );
        Ok(match self.policy {
            // Full-history: one bank per layer execution.
            MemoryPolicy::FullHistory => layer * self.recursions + recursion,
            // Global-local: the only stored stages are recursion 1's.
            MemoryPolicy::GlobalLocal { .. } => {
                ensure!(
                    recursion == 0,
                    InvalidArgument,
                    "tala cache: global-local stores recursion-1 stages only \
                     (later recursions write decoded local K/V)"
                );
                layer
            }
        })
    }

    /// Drops rows beyond `new_rows` (the rollback primitive; rows are
    /// only ever dropped from the tail).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `new_rows > rows()`.
    pub fn truncate(&mut self, new_rows: usize) -> Result<()> {
        let rows = self.rows();
        ensure!(
            new_rows <= rows,
            OutOfRange,
            "tala truncate: {new_rows} beyond rows {rows} (tail drops only)"
        );
        for bank in &mut self.base {
            bank.truncate(new_rows * self.base_dim);
        }
        for bank in &mut self.stages {
            bank.truncate(new_rows * self.stage_dim);
        }
        for bank in &mut self.pos {
            bank.truncate(new_rows * self.pos_dim);
        }
        for ring in &mut self.local {
            ring.retain(|r| (r.pos as usize) < new_rows);
        }
        Ok(())
    }

    /// The snapshot form (plain blobs for the wire).
    pub fn parts(&self) -> TalaCacheParts {
        TalaCacheParts {
            base: self.base.clone(),
            stages: self.stages.clone(),
            pos: self.pos.clone(),
            local: self
                .local
                .iter()
                .map(|ring| {
                    let row_len = 1 + 2 * self.kv + self.pos_dim;
                    let mut buf = Vec::with_capacity(ring.len() * row_len);
                    for r in ring {
                        buf.push(r.pos as f32);
                        buf.extend_from_slice(&r.k);
                        buf.extend_from_slice(&r.v);
                        buf.extend_from_slice(&r.pos_key);
                    }
                    buf
                })
                .collect(),
        }
    }

    /// Rebuilds a cache from parts (the semantic rebuild of the wire
    /// blobs; the configuration must match the one the parts were
    /// snapshotted under).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::DimensionMismatch`] /
    /// [`Error::OutOfRange`] on length mismatches and malformed ring
    /// rows.
    pub fn restore(cfg: &TalaConfig, parts: TalaCacheParts) -> Result<Self> {
        let mut cache = TalaCache::new(cfg)?;
        let rows = parts.base.first().map(|b| b.len() / cache.base_dim).unwrap_or(0);
        ensure!(
            parts.base.len() == cache.base.len(),
            DimensionMismatch,
            "tala restore: {} base banks, expected {}",
            parts.base.len(),
            cache.base.len()
        );
        for (g, bank) in parts.base.iter().enumerate() {
            ensure!(
                bank.len() == rows * cache.base_dim,
                DimensionMismatch,
                "tala restore: base bank {g} has {} elems, expected {rows} rows x d_B {}",
                bank.len(),
                cache.base_dim
            );
        }
        ensure!(
            parts.stages.len() == cache.stage_banks(),
            DimensionMismatch,
            "tala restore: {} stage banks, expected {}",
            parts.stages.len(),
            cache.stage_banks()
        );
        for (b, bank) in parts.stages.iter().enumerate() {
            ensure!(
                bank.len() == rows * cache.stage_dim,
                DimensionMismatch,
                "tala restore: stage bank {b} has {} elems, expected {rows} rows x d_S {}",
                bank.len(),
                cache.stage_dim
            );
        }
        ensure!(
            parts.pos.len() == cache.num_layers,
            DimensionMismatch,
            "tala restore: {} pos banks, expected {}",
            parts.pos.len(),
            cache.num_layers
        );
        for (l, bank) in parts.pos.iter().enumerate() {
            ensure!(
                bank.len() == rows * cache.pos_dim,
                DimensionMismatch,
                "tala restore: pos bank {l} has {} elems, expected {rows} rows x d_p {}",
                bank.len(),
                cache.pos_dim
            );
        }
        if let MemoryPolicy::GlobalLocal { .. } = cache.policy {
            ensure!(
                parts.local.len() == cache.local.len(),
                DimensionMismatch,
                "tala restore: {} local rings, expected {}",
                parts.local.len(),
                cache.local.len()
            );
            let row_len = 1 + 2 * cache.kv + cache.pos_dim;
            for (i, buf) in parts.local.iter().enumerate() {
                ensure!(
                    buf.len() % row_len == 0,
                    DimensionMismatch,
                    "tala restore: local ring {i} has {} elems, not a multiple of {row_len}",
                    buf.len()
                );
                for chunk in buf.chunks_exact(row_len) {
                    let pos = chunk[0];
                    ensure!(
                        pos.is_finite() && pos >= 0.0 && pos.fract() == 0.0,
                        Numerical,
                        "tala restore: local ring {i} position column {pos} is not a \
                         non-negative integer"
                    );
                    ensure!(
                        (pos as usize) < rows,
                        OutOfRange,
                        "tala restore: local ring {i} position {} beyond rows {rows}",
                        pos as usize
                    );
                    cache.local[i].push(LocalRow {
                        pos: pos as u32,
                        k: chunk[1..1 + cache.kv].to_vec(),
                        v: chunk[1 + cache.kv..1 + 2 * cache.kv].to_vec(),
                        pos_key: chunk[1 + 2 * cache.kv..row_len].to_vec(),
                    });
                }
            }
        }
        cache.base = parts.base;
        cache.stages = parts.stages;
        cache.pos = parts.pos;
        Ok(cache)
    }

    /// Materializes the decoded content K/V of reader `(layer,
    /// recursion)` over all rows (the full-history bank decode, paper
    /// Eq. 14 applied per historical position). The reader's stage bank
    /// must be full (`rows` rows).
    fn decode_history(
        &self,
        w: &TalaWeights,
        cfg: &TalaConfig,
        layer: usize,
        recursion: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let rows = self.rows();
        let bank = self.stage_bank(layer, recursion)?;
        ensure!(
            self.stages[bank].len() == rows * self.stage_dim,
            InvalidArgument,
            "tala decode: stage bank {bank} (layer {layer}, recursion {recursion}) has {} \
             rows, expected {rows} (the reader's bank must be full)",
            self.stages[bank].len() / self.stage_dim
        );
        let mut k = vec![0.0f32; checked_dim(rows, self.kv, "tala k rows")?];
        let mut v = vec![0.0f32; k.len()];
        let group = cfg.group_of(layer);
        for j in 0..rows {
            let base = self.base_row(group, j)?;
            let stage = self.stage_row(bank, j)?;
            decode_keys(w, cfg, layer, base, stage, &mut k[j * self.kv..(j + 1) * self.kv])?;
            decode_values(w, cfg, layer, base, stage, &mut v[j * self.kv..(j + 1) * self.kv])?;
        }
        Ok((k, v))
    }

    /// The global–local ring of `(layer, recursion)` (0-based
    /// `recursion >= 1`).
    fn local_ring(&self, layer: usize, recursion: usize) -> Result<&[LocalRow]> {
        ensure!(
            layer < self.num_layers,
            OutOfRange,
            "tala local layer {layer} beyond num_layers {}",
            self.num_layers
        );
        ensure!(
            (1..self.recursions).contains(&recursion),
            OutOfRange,
            "tala local recursion {recursion} outside [1, {})",
            self.recursions
        );
        Ok(&self.local[layer * (self.recursions - 1) + (recursion - 1)])
    }
}

/// Projects queries of one layer execution: content rows
/// `[s_q, n_h·d_h]` and RoPE-rotated positional rows
/// `[s_q, n_h·d_p]` (per-head slices rotated at the query positions).
fn project_queries(
    w: &TalaWeights,
    cfg: &TalaConfig,
    rope: &Rope,
    layer: usize,
    h: &[f32],
    s_q: usize,
    q_positions: &[u32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        rope.dim == cfg.pos_dim,
        DimensionMismatch,
        "tala attention: rope dim {} != pos_dim {}",
        rope.dim,
        cfg.pos_dim
    );
    let kv = cfg.num_heads * cfg.head_dim;
    let mut qc = vec![0.0f32; checked_dim(s_q, kv, "tala q content")?];
    for i in 0..s_q {
        project_row(
            &mut qc[i * kv..(i + 1) * kv],
            &w.q_content[layer],
            &h[i * cfg.hidden..(i + 1) * cfg.hidden],
            kv,
            cfg.hidden,
        );
    }
    let pq = cfg.num_heads * cfg.pos_dim;
    let mut qp = vec![0.0f32; checked_dim(s_q, pq, "tala q pos")?];
    for i in 0..s_q {
        project_row(
            &mut qp[i * pq..(i + 1) * pq],
            &w.q_pos[layer],
            &h[i * cfg.hidden..(i + 1) * cfg.hidden],
            pq,
            cfg.hidden,
        );
        rope.apply_at(&q_positions[i..i + 1], &mut qp[i * pq..(i + 1) * pq], pq, 0)?;
    }
    Ok((qc, qp))
}

/// One layer execution's TALA attention (the public reader).
///
/// Dispatches on the cache policy (paper §3.2):
/// * full-history — the reader attends over its own bank
///   `(layer, recursion)` decoded additively against every historical
///   position's base + stage, with the shared recursion-1 positional
///   keys;
/// * global–local — recursion 1 reads its full-history bank (the
///   global branch); recursions `r >= 1` (0-based) jointly attend to
///   the first-recursion global history and their own `w`-token
///   decoded local window through one softmax, overlapping positions
///   kept as distinct candidates.
///
/// The queries are the **suffix** of the KV sequence
/// (`p_i = rows - s_q + i`, the crate convention; the current-token fix
/// keeps `j == p_i` legal). Output rows are written through the
/// layer's output projection.
///
/// # Errors
/// [`Error::DimensionMismatch`] / [`Error::OutOfRange`] /
/// [`Error::InvalidArgument`] on geometry and protocol violations;
/// [`Error::Numerical`] on non-finite intermediates.
pub fn tala_attention(
    w: &TalaWeights,
    cfg: &TalaConfig,
    rope: &Rope,
    cache: &TalaCache,
    layer: usize,
    recursion: usize,
    h: &[f32],
    s_q: usize,
    out: &mut [f32],
) -> Result<()> {
    cfg.validate()?;
    w.validate(cfg)?;
    ensure!(
        layer < cfg.num_layers,
        OutOfRange,
        "tala attention layer {layer} beyond num_layers {}",
        cfg.num_layers
    );
    ensure!(
        recursion < cfg.recursions,
        OutOfRange,
        "tala attention recursion {recursion} beyond recursions {}",
        cfg.recursions
    );
    ensure!(
        h.len() == s_q * cfg.hidden,
        DimensionMismatch,
        "tala attention h has {} elems, expected s_q {s_q} x hidden {}",
        h.len(),
        cfg.hidden
    );
    ensure!(
        out.len() == s_q * cfg.hidden,
        DimensionMismatch,
        "tala attention out has {} elems, expected s_q {s_q} x hidden {}",
        out.len(),
        cfg.hidden
    );
    ensure!(s_q >= 1, InvalidArgument, "tala attention: empty query batch");
    ensure!(
        s_q <= cache.rows(),
        DimensionMismatch,
        "tala attention: s_q {s_q} beyond cache rows {}",
        cache.rows()
    );
    ensure_finite(h, "tala attention h")?;
    let rows = cache.rows();
    // Absolute query positions (suffix convention).
    let q_positions: Vec<u32> = (rows - s_q..rows).map(|p| p as u32).collect();
    let (qc, qp) = project_queries(w, cfg, rope, layer, h, s_q, &q_positions)?;
    match cache.policy() {
        MemoryPolicy::FullHistory => {
            let (k, v) = cache.decode_history(w, cfg, layer, recursion)?;
            let o = attention_core(cfg, &qc, &qp, &k, &v, cache, layer, s_q, rows)?;
            finish_output(w, cfg, layer, &o, out)
        }
        MemoryPolicy::GlobalLocal { .. } => {
            if recursion == 0 {
                // Recursion 1: the global branch IS its own full history.
                let (k, v) = cache.decode_history(w, cfg, layer, 0)?;
                let o = attention_core(cfg, &qc, &qp, &k, &v, cache, layer, s_q, rows)?;
                finish_output(w, cfg, layer, &o, out)
            } else {
                // Global slots: the first-recursion bank + shared
                // positional keys. Local slots: the own-recursion
                // decoded ring (paper §3.2 "Global–local memory").
                let (gk, gv) = cache.decode_history(w, cfg, layer, 0)?;
                let ring = cache.local_ring(layer, recursion)?;
                let o =
                    global_local_core(cfg, &qc, &qp, &gk, &gv, cache, layer, ring, s_q, rows)?;
                finish_output(w, cfg, layer, &o, out)
            }
        }
    }
}

/// The single-softmax causal attention core over materialized decoded
/// K/V and the shared positional keys — per query `i` (absolute
/// position `p_i = rows - s_q + i`), per head, candidates `j <= p_i`
/// in ascending order, scores `(q_c·k_c + q_p·pos) / √d_a`.
fn attention_core(
    cfg: &TalaConfig,
    qc: &[f32],
    qp: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &TalaCache,
    layer: usize,
    s_q: usize,
    rows: usize,
) -> Result<Vec<f32>> {
    let kv = cfg.num_heads * cfg.head_dim;
    let mut o = vec![0.0f32; s_q * kv];
    let inv = 1.0 / (cfg.score_dim() as f32).sqrt();
    for i in 0..s_q {
        let p_i = rows - s_q + i;
        // The shared positional keys are head-invariant — hoist the
        // per-j row once per query (the per-element dots and their
        // order are unchanged, so the outputs stay bit-identical to
        // the per-call form).
        let pos_rows: Vec<&[f32]> =
            (0..=p_i).map(|j| cache.pos_row(layer, j)).collect::<Result<_>>()?;
        for h in 0..cfg.num_heads {
            let qch = &qc[i * kv + h * cfg.head_dim..i * kv + (h + 1) * cfg.head_dim];
            let qph =
                &qp[i * cfg.num_heads * cfg.pos_dim + h * cfg.pos_dim
                    ..i * cfg.num_heads * cfg.pos_dim + (h + 1) * cfg.pos_dim];
            // Pass 1: the score row (j ascending) and its max.
            let mut scores = vec![0.0f32; p_i + 1];
            let mut max = f32::NEG_INFINITY;
            for (j, s) in scores.iter_mut().enumerate() {
                let kch = &k[j * kv + h * cfg.head_dim..j * kv + (h + 1) * cfg.head_dim];
                let sc = (dot(qch, kch) + dot(qph, pos_rows[j])) * inv;
                ensure!(
                    sc.is_finite(),
                    Numerical,
                    "tala attention score (q {i}, j {j}, head {h}) is not finite"
                );
                *s = sc;
                if sc > max {
                    max = sc;
                }
            }
            // Pass 2: the softmax accumulation over the cached row.
            let mut sum = 0.0f32;
            let mut acc = vec![0.0f32; cfg.head_dim];
            for j in 0..=p_i {
                let wgt = (scores[j] - max).exp();
                sum += wgt;
                let vh = &v[j * kv + h * cfg.head_dim..j * kv + (h + 1) * cfg.head_dim];
                for c in 0..cfg.head_dim {
                    acc[c] += wgt * vh[c];
                }
            }
            ensure!(sum > 0.0, Numerical, "tala attention softmax sum underflowed");
            let oh = &mut o[i * kv + h * cfg.head_dim..i * kv + (h + 1) * cfg.head_dim];
            for c in 0..cfg.head_dim {
                oh[c] = acc[c] / sum;
            }
        }
    }
    Ok(o)
}

/// The global–local single-softmax core (paper §3.2 "Global–local
/// memory"): per query, the candidate list is the first-recursion
/// global history (ascending), then the own-recursion decoded local
/// window (ascending) — overlapping positions appear as distinct
/// candidates under one softmax.
#[allow(clippy::too_many_arguments)]
fn global_local_core(
    cfg: &TalaConfig,
    qc: &[f32],
    qp: &[f32],
    gk: &[f32],
    gv: &[f32],
    cache: &TalaCache,
    layer: usize,
    ring: &[LocalRow],
    s_q: usize,
    rows: usize,
) -> Result<Vec<f32>> {
    let kv = cfg.num_heads * cfg.head_dim;
    let mut o = vec![0.0f32; s_q * kv];
    let inv = 1.0 / (cfg.score_dim() as f32).sqrt();
    for i in 0..s_q {
        let p_i = rows - s_q + i;
        // The shared positional keys are head-invariant — hoisted once
        // per query (bit-identical dot order to the per-call form).
        let pos_rows: Vec<&[f32]> =
            (0..=p_i).map(|j| cache.pos_row(layer, j)).collect::<Result<_>>()?;
        for h in 0..cfg.num_heads {
            let qch = &qc[i * kv + h * cfg.head_dim..i * kv + (h + 1) * cfg.head_dim];
            let qph =
                &qp[i * cfg.num_heads * cfg.pos_dim + h * cfg.pos_dim
                    ..i * cfg.num_heads * cfg.pos_dim + (h + 1) * cfg.pos_dim];
            // Pass 1: the global score row (j ascending), then the
            // local ring entries (ring order) — one candidate list.
            let mut gscores = vec![0.0f32; p_i + 1];
            let mut lscores = Vec::with_capacity(ring.len());
            let mut max = f32::NEG_INFINITY;
            for (j, s) in gscores.iter_mut().enumerate() {
                let kch = &gk[j * kv + h * cfg.head_dim..j * kv + (h + 1) * cfg.head_dim];
                let sc = (dot(qch, kch) + dot(qph, pos_rows[j])) * inv;
                ensure!(sc.is_finite(), Numerical, "tala global-local score not finite");
                *s = sc;
                if sc > max {
                    max = sc;
                }
            }
            for row in ring {
                if (row.pos as usize) <= p_i {
                    let kch = &row.k[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    let sc = (dot(qch, kch) + dot(qph, &row.pos_key)) * inv;
                    ensure!(sc.is_finite(), Numerical, "tala global-local score not finite");
                    lscores.push(sc);
                    if sc > max {
                        max = sc;
                    }
                }
            }
            // Pass 2: the joint softmax over the cached candidate list.
            let mut sum = 0.0f32;
            let mut acc = vec![0.0f32; cfg.head_dim];
            for (j, &sc) in gscores.iter().enumerate() {
                let wgt = (sc - max).exp();
                sum += wgt;
                let vh = &gv[j * kv + h * cfg.head_dim..j * kv + (h + 1) * cfg.head_dim];
                for c in 0..cfg.head_dim {
                    acc[c] += wgt * vh[c];
                }
            }
            let mut li = 0usize;
            for row in ring {
                if (row.pos as usize) <= p_i {
                    let wgt = (lscores[li] - max).exp();
                    li += 1;
                    sum += wgt;
                    let vh = &row.v[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    for c in 0..cfg.head_dim {
                        acc[c] += wgt * vh[c];
                    }
                }
            }
            ensure!(sum > 0.0, Numerical, "tala global-local softmax underflowed");
            let oh = &mut o[i * kv + h * cfg.head_dim..i * kv + (h + 1) * cfg.head_dim];
            for c in 0..cfg.head_dim {
                oh[c] = acc[c] / sum;
            }
        }
    }
    Ok(o)
}

/// Applies the layer's output projection to the concatenated head
/// outputs.
fn finish_output(
    w: &TalaWeights,
    cfg: &TalaConfig,
    layer: usize,
    o: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let kv = cfg.num_heads * cfg.head_dim;
    for i in 0..o.len() / kv {
        project_row(
            &mut out[i * cfg.hidden..(i + 1) * cfg.hidden],
            &w.out_proj[layer],
            &o[i * kv..(i + 1) * kv],
            cfg.hidden,
            kv,
        );
    }
    ensure_finite(out, "tala attention out")?;
    Ok(())
}

/// `out = W · x` for a row-major `[rows, cols]` weight (sequential-`u`
/// accumulation — the crate determinism contract).
fn project_row(out: &mut [f32], w: &[f32], x: &[f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    for r in 0..rows {
        out[r] = dot(&w[r * cols..r * cols + cols], x);
    }
}

/// Convenience: builds a default decoupled-RoPE table for a TALA
/// configuration (half-split pairs, the MLA rotation convention used
/// by this port).
///
/// # Errors
/// [`Error::InvalidArgument`] from the rope builder.
pub fn tala_rope(cfg: &TalaConfig, max_position: usize) -> Result<Rope> {
    Rope::new(cfg.pos_dim, RopeStyle::HalfSplit, 10_000.0, None, max_position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tala::BaseWriter;
    use deepinfer_core::rng::Philox;

    fn tiny_looped() -> TalaConfig {
        let cfg = TalaConfig {
            hidden: 16,
            num_layers: 3,
            recursions: 2,
            num_heads: 2,
            head_dim: 8,
            base_dim: 8,
            stage_dim: 4,
            pos_dim: 4,
            group_size: 3,
            base_writer: BaseWriter::Token,
            split_base: None,
            local_window: None,
            update_norm: false,
            vocab: 0,
        };
        cfg.validate().unwrap();
        cfg
    }

    /// Deterministic per-(ℓ, r) hidden banks `[L·R][t][hidden]`.
    fn hiddens(cfg: &TalaConfig, t: usize) -> Vec<Vec<f32>> {
        let mut rng = Philox::new(31, 5);
        (0..cfg.num_layers * cfg.recursions)
            .map(|_| {
                let mut bank = vec![0.0f32; t * cfg.hidden];
                rng.fill_uniform(&mut bank, -1.0, 1.0);
                bank
            })
            .collect()
    }

    /// Builds a full-history cache following the per-token protocol.
    fn build_full_history(
        cfg: &TalaConfig,
        w: &TalaWeights,
        rope: &Rope,
        t: usize,
    ) -> (TalaCache, Vec<Vec<f32>>) {
        let hiddens = hiddens(cfg, t);
        let mut cache = TalaCache::new(cfg).unwrap();
        for j in 0..t {
            let e = &hiddens[0][j * cfg.hidden..(j + 1) * cfg.hidden]; // h^(0) stand-in
            let ctx = TokenContext {
                token_id: j as u32,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: e,
                prev: [&[], &[], &[]],
            };
            cache.write_token_base(w, cfg, &ctx).unwrap();
            for l in 0..cfg.num_layers {
                for r in 0..cfg.recursions {
                    let bank = &hiddens[l * cfg.recursions + r];
                    let hj = &bank[j * cfg.hidden..(j + 1) * cfg.hidden];
                    cache.write_stage(w, cfg, l, r, j, hj).unwrap();
                    if r == 0 {
                        cache.write_pos(w, cfg, rope, l, j, hj).unwrap();
                    }
                }
            }
        }
        (cache, hiddens)
    }

    #[test]
    fn full_history_attention_is_deterministic_and_causal() {
        let cfg = tiny_looped();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(3, 3));
        let rope = tala_rope(&cfg, 64).unwrap();
        let (cache, _) = build_full_history(&cfg, &w, &rope, 7);
        let h = vec![0.1f32; cfg.hidden]; // one decode query (suffix of 1)
        let mut out1 = vec![0.0f32; cfg.hidden];
        let mut out2 = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &h, 1, &mut out1).unwrap();
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &h, 1, &mut out2).unwrap();
        assert_eq!(out1, out2);
        assert!(out1.iter().all(|v| v.is_finite()));
        // Banks (1,0) vs (1,1) hold different stages, so the two
        // recursions must read differently.
        let mut out_r0 = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 0, &h, 1, &mut out_r0).unwrap();
        assert_ne!(out1, out_r0);
        // A query batch may not exceed the cache.
        assert!(tala_attention(&w, &cfg, &rope, &cache, 1, 1, &h, 8, &mut out1).is_err());
    }

    #[test]
    fn token_parallel_prefill_protocol_fills_out_of_lockstep_banks() {
        // The paper's training protocol: recursion r processes ALL
        // tokens before r+1 — banks fill whole-sequence at a time,
        // never in per-token lockstep across recursions.
        let cfg = tiny_looped();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(41, 2));
        let rope = tala_rope(&cfg, 64).unwrap();
        let t = 5;
        let hiddens = hiddens(&cfg, t);
        let mut cache = TalaCache::new(&cfg).unwrap();
        // Base rows for the whole sequence first.
        for j in 0..t {
            let e = &hiddens[0][j * cfg.hidden..(j + 1) * cfg.hidden];
            let ctx = TokenContext {
                token_id: j as u32,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: e,
                prev: [&[], &[], &[]],
            };
            cache.write_token_base(&w, &cfg, &ctx).unwrap();
        }
        // Recursion-major stage/pos fills.
        for r in 0..cfg.recursions {
            for l in 0..cfg.num_layers {
                let bank = &hiddens[l * cfg.recursions + r];
                for j in 0..t {
                    let hj = &bank[j * cfg.hidden..(j + 1) * cfg.hidden];
                    cache.write_stage(&w, &cfg, l, r, j, hj).unwrap();
                    if r == 0 {
                        cache.write_pos(&w, &cfg, &rope, l, j, hj).unwrap();
                    }
                }
            }
        }
        assert_eq!(cache.rows(), t);
        let hq = hiddens[cfg.recursions + 1][4 * cfg.hidden..].to_vec();
        let mut out = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &hq, 1, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn incremental_decode_is_bit_identical_to_batch() {
        let cfg = tiny_looped();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(5, 9));
        let rope = tala_rope(&cfg, 64).unwrap();
        let t = 6;
        let (full, hiddens) = build_full_history(&cfg, &w, &rope, t);
        // Batch: last 3 queries at layer 1, recursion 1.
        let s_q = 3;
        let h: Vec<f32> =
            hiddens[cfg.recursions + 1][(t - s_q) * cfg.hidden..].to_vec();
        let mut batch = vec![0.0f32; s_q * cfg.hidden];
        tala_attention(&w, &cfg, &rope, &full, 1, 1, &h, s_q, &mut batch).unwrap();
        // Incremental: grow the cache one token at a time; the newest
        // query each step must match the batch row bit-exactly.
        let mut inc = TalaCache::new(&cfg).unwrap();
        for j in 0..t {
            let e = hiddens[0][j * cfg.hidden..(j + 1) * cfg.hidden].to_vec();
            let ctx = TokenContext {
                token_id: j as u32,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: &e,
                prev: [&[], &[], &[]],
            };
            inc.write_token_base(&w, &cfg, &ctx).unwrap();
            for l in 0..cfg.num_layers {
                for r in 0..cfg.recursions {
                    let bank = &hiddens[l * cfg.recursions + r];
                    let hj = &bank[j * cfg.hidden..(j + 1) * cfg.hidden];
                    inc.write_stage(&w, &cfg, l, r, j, hj).unwrap();
                    if r == 0 {
                        inc.write_pos(&w, &cfg, &rope, l, j, hj).unwrap();
                    }
                }
            }
            let mut step = vec![0.0f32; cfg.hidden];
            let hq = &hiddens[cfg.recursions + 1][j * cfg.hidden..(j + 1) * cfg.hidden];
            tala_attention(&w, &cfg, &rope, &inc, 1, 1, hq, 1, &mut step).unwrap();
            // The batch covers the last s_q tokens; compare once the
            // incremental frontier reaches it.
            if j + s_q >= t {
                let row = j + s_q - t;
                assert_eq!(
                    step.as_slice(),
                    &batch[row * cfg.hidden..(row + 1) * cfg.hidden],
                    "token {j}: incremental != batch"
                );
            }
        }
    }

    #[test]
    fn truncate_rolls_back_and_reappends_reproduce() {
        let cfg = tiny_looped();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(7, 1));
        let rope = tala_rope(&cfg, 64).unwrap();
        let t = 5;
        let (mut cache, hiddens) = build_full_history(&cfg, &w, &rope, t);
        // Decode at full length.
        let hq = hiddens[cfg.recursions + 1][4 * cfg.hidden..].to_vec();
        let mut out_full = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &hq, 1, &mut out_full).unwrap();
        // Truncate to 4, re-append token 4, decode again — bit-exact.
        cache.truncate(4).unwrap();
        assert_eq!(cache.rows(), 4);
        let e = hiddens[0][4 * cfg.hidden..5 * cfg.hidden].to_vec();
        let ctx = TokenContext {
            token_id: 4,
            prev_token_id: TokenContext::BOS_SENTINEL,
            embedding: &e,
            prev: [&[], &[], &[]],
        };
        cache.write_token_base(&w, &cfg, &ctx).unwrap();
        for l in 0..cfg.num_layers {
            for r in 0..cfg.recursions {
                let bank = &hiddens[l * cfg.recursions + r];
                let hj = &bank[4 * cfg.hidden..5 * cfg.hidden];
                cache.write_stage(&w, &cfg, l, r, 4, hj).unwrap();
                if r == 0 {
                    cache.write_pos(&w, &cfg, &rope, l, 4, hj).unwrap();
                }
            }
        }
        let mut out_redone = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &hq, 1, &mut out_redone).unwrap();
        assert_eq!(out_full, out_redone);
        assert!(cache.truncate(6).is_err());
    }

    #[test]
    fn parts_snapshot_restore_round_trip() {
        let cfg = tiny_looped();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(13, 2));
        let rope = tala_rope(&cfg, 64).unwrap();
        let (cache, _) = build_full_history(&cfg, &w, &rope, 5);
        let parts = cache.parts();
        let restored = TalaCache::restore(&cfg, parts).unwrap();
        assert_eq!(cache, restored);
        // Mismatched lengths are rejected.
        let mut bad = cache.parts();
        bad.base[0].push(0.0);
        assert!(TalaCache::restore(&cfg, bad).is_err());
        let mut bad2 = cache.parts();
        bad2.stages.pop();
        assert!(TalaCache::restore(&cfg, bad2).is_err());
    }

    #[test]
    fn global_local_overlaps_are_distinct_candidates() {
        let mut cfg = tiny_looped();
        cfg.local_window = Some(2);
        cfg.validate().unwrap();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(17, 4));
        let rope = tala_rope(&cfg, 64).unwrap();
        let t = 6;
        let hiddens = hiddens(&cfg, t);
        let mut cache = TalaCache::new(&cfg).unwrap();
        for j in 0..t {
            let e = &hiddens[0][j * cfg.hidden..(j + 1) * cfg.hidden];
            let ctx = TokenContext {
                token_id: j as u32,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: e,
                prev: [&[], &[], &[]],
            };
            cache.write_token_base(&w, &cfg, &ctx).unwrap();
        }
        for l in 0..cfg.num_layers {
            // Recursion 1: global stages + shared pos keys.
            let bank = &hiddens[l * cfg.recursions];
            for j in 0..t {
                let hj = &bank[j * cfg.hidden..(j + 1) * cfg.hidden];
                cache.write_stage(&w, &cfg, l, 0, j, hj).unwrap();
                cache.write_pos(&w, &cfg, &rope, l, j, hj).unwrap();
            }
            // Later recursions: local rings only.
            for r in 1..cfg.recursions {
                let bank = &hiddens[l * cfg.recursions + r];
                for j in 0..t {
                    let hj = &bank[j * cfg.hidden..(j + 1) * cfg.hidden];
                    cache.write_local_kv(&w, &cfg, &rope, l, r, j, hj).unwrap();
                }
            }
        }
        // Ring length is capped at the window.
        for ring in &cache.local {
            assert!(ring.len() <= 2);
        }
        // Recursion-1 read is the global branch (full history).
        let hq = hiddens[cfg.recursions][5 * cfg.hidden..].to_vec();
        let mut out_g = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 0, &hq, 1, &mut out_g).unwrap();
        // Later-recursion read runs the joint softmax over global
        // history + local window (positions 4, 5 appear in BOTH sets as
        // distinct candidates) and stays finite.
        let hq2 = hiddens[cfg.recursions + 1][5 * cfg.hidden..].to_vec();
        let mut out_l = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 1, 1, &hq2, 1, &mut out_l).unwrap();
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert_ne!(out_g, out_l);
        // Writing a later-recursion stage under the global-local policy
        // is a protocol error, as is a local write at recursion 1 or on
        // a full-history cache.
        assert!(cache.write_stage(&w, &cfg, 0, 1, 0, &hiddens[1]).is_err());
        assert!(cache.write_local_kv(&w, &cfg, &rope, 0, 0, 0, &hiddens[1]).is_err());
        let mut fh = TalaCache::new(&tiny_looped()).unwrap();
        assert!(fh.write_local_kv(&w, &tiny_looped(), &rope, 0, 1, 0, &hiddens[1]).is_err());
    }

    #[test]
    fn grouped_base_reads_use_the_group_bank() {
        let mut cfg = tiny_looped();
        cfg.group_size = 1; // 3 groups
        cfg.validate().unwrap();
        let w = TalaWeights::from_config(&cfg, &mut Philox::new(19, 6));
        let rope = tala_rope(&cfg, 64).unwrap();
        let t = 4;
        let hiddens = hiddens(&cfg, t);
        let mut cache = TalaCache::new(&cfg).unwrap();
        // Token-parallel grouped writes: group g's row for every
        // position, in any group order.
        for j in 0..t {
            for g in 0..cfg.num_groups() {
                let src = g * cfg.recursions; // recursion-1 bank of layer ℓ_g
                cache
                    .write_group_base(
                        &w,
                        &cfg,
                        g,
                        &hiddens[src][j * cfg.hidden..(j + 1) * cfg.hidden],
                    )
                    .unwrap();
            }
        }
        for l in 0..cfg.num_layers {
            for r in 0..cfg.recursions {
                let idx = (l * cfg.recursions + r) % hiddens.len();
                for j in 0..t {
                    let hj = &hiddens[idx][j * cfg.hidden..(j + 1) * cfg.hidden];
                    cache.write_stage(&w, &cfg, l, r, j, hj).unwrap();
                    if r == 0 {
                        cache.write_pos(&w, &cfg, &rope, l, j, hj).unwrap();
                    }
                }
            }
        }
        assert_eq!(cache.rows(), t);
        let hq = vec![0.25f32; cfg.hidden];
        let mut out = vec![0.0f32; cfg.hidden];
        tala_attention(&w, &cfg, &rope, &cache, 2, 1, &hq, 1, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        // Token bases are rejected under grouped sharing, and grouped
        // bases on a full-stack cache.
        let ctx = TokenContext {
            token_id: 0,
            prev_token_id: 0,
            embedding: &hq,
            prev: [&[], &[], &[]],
        };
        assert!(cache.write_token_base(&w, &cfg, &ctx).is_err());
        let mut fs = TalaCache::new(&tiny_looped()).unwrap();
        assert!(fs.write_group_base(&w, &tiny_looped(), 0, &hq).is_err());
    }
}
