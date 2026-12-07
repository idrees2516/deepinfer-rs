//! Configuration and storage accounting for the M4 (MiniMax-M4) serving lane — MSA2 (arXiv:2612.08765 §2.1) and MFlashKV (§3.3.2).
//!
//! The [`Msa2Config`] carries the M4 operating points verbatim from the paper:
//!
//! * **Main Branch** — shared-KV MQA: `H_q = 128` query heads share a
//!   single KV head (`H_kv = 1`) of `d_h = 256`; RoPE rotates the first
//!   `d_R = 64` rotary dims and the value is the rotary-FREE tail
//!   `v_j = c_j^N ∈ R^{d_h - d_R}` (Eq. 1), so `K` and `V` share one
//!   underlying 256-dim tensor per token per layer.
//! * **fine-grained block sparsity** — `B_k = 16`-token blocks with
//!   `k = 128` selected blocks, retaining the 2,048-token attention
//!   budget at 8× finer granularity than MSA (`B_k = 128, k = 16`).
//! * **compressed multi-head indexer** — `H_I = 16` index query heads,
//!   a single index key head of `d_I = 128` (RoPE on 64 of the 128
//!   dims), and 4× key-sequence compression (`W = 4` consecutive keys
//!   pooled per window; 4 compressed keys per 16-token block).
//! * **indexer lookahead** — the block selection of layer `n` is
//!   computed at layer `n - m` with `m = 2`.
//! * **HBM-resident layers** — the first `hbm_layers` layers (M4: 2)
//!   keep their KV in HBM, outside the LRU slot pool and never
//!   SSD-paged: "Layers 0 and 1 have no source two layers earlier; they
//!   index from their own inputs and keep their KV in HBM"
//!   (MFlashKV §5.2; the pool is "all HBM left on a decode GPU after
//!   weights, runtime buffers, the compressed index, and layers 0–1's
//!   KV", §6.1).
//!
//! ## Storage accounting (§3.1 / §3.3.2; MFlashKV §5.3)
//!
//! At 8-bit precision the per-token per-layer KV footprint is the 256-dim shared vector plus the 4×-compressed 128-dim index key: `256 + 128/4 = 288` bytes. A 16-token block of the shared KV is `16 × 256 = 4096` bytes — exactly one 4 KiB SSD page, eliminating read amplification. The **deployed** index form is FP4 block-scaled (`M4` report §2.4.2: "Both indexer queries and keys undergo block-scaled FP4 quantization"): each pooled 128-dim key packs into `128/2 = 64` E2M1 bytes plus `128/16 = 8` E4M3 scale bytes — **72 B per pooled key**, `72/4 = 18` B per token per layer, and `4 × 72 = 288` B per 16-token block — "the index footprint [comes] down to 18 B per token and layer... 288 B [per block], a 14.2× overall reduction" (MFlashKV §5.3). The compressed index stays resident in HBM. At the 1M-token context, 16-token blocks yield 65,536 candidates whose block IDs fit in 16 bits — the packed-u32 TopK constraint ([`Msa2Config::max_blocks`]).

use deepinfer_core::rope::RopeStyle;
use deepinfer_core::{ensure, Result};

/// MSA2 / MFlashKV configuration (the M4 attention geometry).
#[derive(Debug, Clone, PartialEq)]
pub struct Msa2Config {
    /// Model hidden size the projections read from.
    pub hidden_size: usize,
    /// Query heads `H_q` of the Main Branch (M4: 128).
    pub q_heads: usize,
    /// Shared KV heads `H_kv` (M4: 1 — full MQA).
    pub kv_heads: usize,
    /// Main-Branch head dim `d_h` (M4: 256).
    pub head_dim: usize,
    /// Rotary dims `d_R` of each main head (M4: 64); the value is the rotary-free tail `d_h - d_R`.
    pub rotary_dim: usize,
    /// Index query heads `H_I` (M4: 16).
    pub index_heads: usize,
    /// Index head dim `d_I` (M4: 128, single index key head).
    pub index_dim: usize,
    /// Rotary dims of each index head (M4: 64 of the 128).
    pub index_rotary_dim: usize,
    /// Logical selection block size `B_k` in tokens (M4: 16).
    pub block_size: usize,
    /// Selected blocks per query `k` (M4: 128 → 2048 tokens).
    pub topk_blocks: usize,
    /// Index-key compression window `W` (M4: 4 consecutive keys).
    pub compress_window: usize,
    /// Indexer lookahead distance `m` (M4: 2).
    pub lookahead: usize,
    /// Layers whose KV stays HBM-resident — never in the LRU slot pool, never SSD-paged (M4: 2, the first `m` layers; MFlashKV §5.2: layers with no source two layers earlier "index from their own inputs and keep their KV in HBM").
    pub hbm_layers: usize,
    /// RoPE base `theta`.
    pub rope_base: f64,
    /// Rotary pairing layout (modeling choice: rotate-half / "neox", the Llama/DeepSeek convention; the paper does not pin the pairing).
    pub rope_style: RopeStyle,
    /// Sink blocks always selected: the first block of the sequence (M4: 1).
    pub sink_blocks: usize,
    /// Local blocks always selected: the query's own block and the `local_blocks - 1` preceding it (M4: 1).
    pub local_blocks: usize,
    /// RoPE position cache size (positions `[0, max_position)`).
    pub max_position: usize,
}

impl Msa2Config {
    /// The M4 operating point for a model with the given hidden size (7168 in the paper, §4.2: 68 layers, first four dense, all attention layers MSA2 with the first two layers omitting lookahead).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] when `hidden_size` or `max_position` is zero.
    pub fn m4_default(hidden_size: usize, max_position: usize) -> Result<Self> {
        let cfg = Msa2Config {
            hidden_size,
            q_heads: 128,
            kv_heads: 1,
            head_dim: 256,
            rotary_dim: 64,
            index_heads: 16,
            index_dim: 128,
            index_rotary_dim: 64,
            block_size: 16,
            topk_blocks: 128,
            compress_window: 4,
            lookahead: 2,
            hbm_layers: 2,
            rope_base: 10000.0,
            rope_style: RopeStyle::HalfSplit,
            sink_blocks: 1,
            local_blocks: 1,
            max_position,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Field validation (the shared front of every entry point).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a non-positive field, an odd rotary dim, `d_R > d_h`, `W` that does not divide `B_k` (the paper's aligned 4-per-16 layout), a `B_k` that cannot tile the pages, or `m == 0`.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size >= 1, InvalidArgument, "hidden_size must be >= 1");
        ensure!(self.q_heads >= 1, InvalidArgument, "q_heads must be >= 1");
        ensure!(self.kv_heads >= 1, InvalidArgument, "kv_heads must be >= 1");
        ensure!(
            self.kv_heads == 1,
            InvalidArgument,
            "MSA2 is full MQA: kv_heads must be 1 (the paper's shared-KV design, H_q/H_kv = G = 128)"
        );
        ensure!(
            self.q_heads % self.kv_heads == 0,
            InvalidArgument,
            "q_heads ({}) must be a multiple of kv_heads ({})",
            self.q_heads,
            self.kv_heads
        );
        ensure!(self.head_dim >= 1, InvalidArgument, "head_dim must be >= 1");
        ensure!(self.rotary_dim % 2 == 0, InvalidArgument, "rotary_dim must be even (got {})", self.rotary_dim);
        ensure!(
            self.rotary_dim <= self.head_dim,
            InvalidArgument,
            "rotary_dim ({}) exceeds head_dim ({})",
            self.rotary_dim,
            self.head_dim
        );
        ensure!(self.index_heads >= 1, InvalidArgument, "index_heads must be >= 1");
        ensure!(self.index_dim >= 1, InvalidArgument, "index_dim must be >= 1");
        ensure!(
            self.index_rotary_dim % 2 == 0,
            InvalidArgument,
            "index_rotary_dim must be even (got {})",
            self.index_rotary_dim
        );
        ensure!(
            self.index_rotary_dim <= self.index_dim,
            InvalidArgument,
            "index_rotary_dim ({}) exceeds index_dim ({})",
            self.index_rotary_dim,
            self.index_dim
        );
        ensure!(self.block_size >= 1, InvalidArgument, "block_size must be >= 1");
        ensure!(self.topk_blocks >= 1, InvalidArgument, "topk_blocks must be >= 1");
        ensure!(self.compress_window >= 1, InvalidArgument, "compress_window must be >= 1");
        ensure!(
            self.block_size % self.compress_window == 0,
            InvalidArgument,
            "compress_window ({}) must divide block_size ({}) — the paper's aligned 4-per-16 layout",
            self.compress_window,
            self.block_size
        );
        ensure!(self.lookahead >= 1, InvalidArgument, "lookahead must be >= 1 (M4: 2)");
        ensure!(
            self.hbm_layers >= self.lookahead,
            InvalidArgument,
            "hbm_layers ({}) must be >= lookahead ({}) — the first m layers index from their own inputs and keep their KV in HBM (MFlashKV §5.2)",
            self.hbm_layers,
            self.lookahead
        );
        ensure!(
            self.index_dim % 2 == 0,
            InvalidArgument,
            "index_dim ({}) must be even — FP4 nibble packing pairs two dims per byte (the deployed index form, M4 report §2.4.2)",
            self.index_dim
        );
        ensure!(
            self.sink_blocks <= self.topk_blocks,
            InvalidArgument,
            "sink_blocks ({}) exceeds the block budget topk_blocks ({})",
            self.sink_blocks,
            self.topk_blocks
        );
        ensure!(
            self.local_blocks <= self.topk_blocks,
            InvalidArgument,
            "local_blocks ({}) exceeds the block budget topk_blocks ({})",
            self.local_blocks,
            self.topk_blocks
        );
        ensure!(self.max_position >= 1, InvalidArgument, "max_position must be >= 1");
        ensure!(self.rope_base > 1.0, InvalidArgument, "rope_base must exceed 1.0");
        Ok(())
    }

    /// The rotary-free value dim `d_h - d_R` (M4: 192).
    pub fn value_dim(&self) -> usize {
        self.head_dim - self.rotary_dim
    }

    /// The Q/KV head ratio `G = H_q / H_kv` (M4: 128, §3.1).
    pub fn qkv_ratio(&self) -> usize {
        self.q_heads / self.kv_heads
    }

    /// Compressed index keys per 16-token block `B_k / W` (M4: 4).
    pub fn compressed_per_block(&self) -> usize {
        self.block_size / self.compress_window
    }

    /// The selected-token attention budget `k · B_k` (M4: 2048).
    pub fn attention_budget(&self) -> usize {
        self.topk_blocks * self.block_size
    }

    /// The packed-u32 TopK block-ID capacity: 16-bit block IDs (M4: 65,536 blocks = 1,048,576 tokens at `B_k = 16`).
    pub fn max_blocks(&self) -> usize {
        1usize << 16
    }

    /// Per-token per-layer KV bytes at 8-bit precision: the shared `d_h`-dim vector plus the `W`-compressed `d_I`-dim index key (M4: `256 + 32 = 288`).
    pub fn kv_bytes_per_token_per_layer(&self) -> usize {
        self.kv_heads * self.head_dim + self.index_dim / self.compress_window
    }

    /// Bytes of one paged KV block at 8-bit precision — one 4 KiB SSD page per `(layer, block)` (M4: `16 × 256 = 4096`).
    pub fn page_bytes(&self) -> usize {
        self.block_size * self.kv_heads * self.head_dim
    }

    /// Number of blocks covering `tokens` (rounded up).
    pub fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size)
    }

    /// The FP4 block-scaled scale group for the pooled index keys: the largest of {16, 8, 4, 2} dividing `d_I` (the deployed M4 group is 16 — `72 B = 128/2 + 128/16` per pooled key; smaller test geometries keep a power-of-two group).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] when no power-of-two group divides `d_I` (impossible after [`Msa2Config::validate`]).
    pub fn index_fp4_group(&self) -> Result<usize> {
        crate::fp4index::fp4_group(self.index_dim)
    }

    /// FP4 bytes per pooled index key: `d_I/2` packed E2M1 nibbles + `d_I/group` E4M3 scale bytes (M4: `64 + 8 = 72`, MFlashKV §5.3).
    ///
    /// # Errors
    /// Propagates [`Msa2Config::index_fp4_group`].
    pub fn index_fp4_bytes_per_pooled_key(&self) -> Result<usize> {
        let group = self.index_fp4_group()?;
        Ok(self.index_dim / 2 + self.index_dim / group)
    }

    /// Deployed index bytes per token per layer: one pooled key per `W` tokens (M4: `72/4 = 18`, MFlashKV §5.3).
    ///
    /// # Errors
    /// Propagates [`Msa2Config::index_fp4_group`].
    pub fn index_bytes_per_token_per_layer(&self) -> Result<usize> {
        Ok(self.index_fp4_bytes_per_pooled_key()?.div_ceil(self.compress_window))
    }

    /// Bytes of one block's compressed-index page: `B_k/W` pooled keys per block (M4: `4 × 72 = 288` — the block-granular index page on the SSD tier).
    ///
    /// # Errors
    /// Propagates [`Msa2Config::index_fp4_group`].
    pub fn index_page_bytes(&self) -> Result<usize> {
        Ok(self.compressed_per_block() * self.index_fp4_bytes_per_pooled_key()?)
    }

    /// Deployed per-token per-layer KV+index bytes: the shared 8-bit KV vector plus the FP4 compressed index (M4: `256 + 18 = 274`).
    ///
    /// # Errors
    /// Propagates [`Msa2Config::index_fp4_group`].
    pub fn kv_bytes_per_token_per_layer_deployed(&self) -> Result<usize> {
        Ok(self.kv_heads * self.head_dim + self.index_bytes_per_token_per_layer()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m4_default_matches_the_paper() {
        let cfg = Msa2Config::m4_default(7168, 8192).unwrap();
        assert_eq!(cfg.q_heads, 128);
        assert_eq!(cfg.kv_heads, 1);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rotary_dim, 64);
        assert_eq!(cfg.value_dim(), 192);
        assert_eq!(cfg.index_heads, 16);
        assert_eq!(cfg.index_dim, 128);
        assert_eq!(cfg.index_rotary_dim, 64);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.topk_blocks, 128);
        assert_eq!(cfg.compress_window, 4);
        assert_eq!(cfg.lookahead, 2);
        assert_eq!(cfg.hbm_layers, 2);
        assert_eq!(cfg.sink_blocks, 1);
        assert_eq!(cfg.local_blocks, 1);
    }

    #[test]
    fn m4_accounting_to_the_byte() {
        let cfg = Msa2Config::m4_default(7168, 8192).unwrap();
        // §3.1: G = 128.
        assert_eq!(cfg.qkv_ratio(), 128);
        // §2.1: 2,048-token budget at 8x finer granularity than MSA.
        assert_eq!(cfg.attention_budget(), 2048);
        // §2.1: four compressed keys per 16-token block.
        assert_eq!(cfg.compressed_per_block(), 4);
        // §3.1: 288 B/token/layer at 8-bit (256 shared + 32 index).
        assert_eq!(cfg.kv_bytes_per_token_per_layer(), 288);
        // §3.1: one 4 KiB page per block, no read amplification.
        assert_eq!(cfg.page_bytes(), 4096);
        // §3.1: 65,536 candidates at the 1M-token context.
        assert_eq!(cfg.max_blocks(), 65_536);
        assert_eq!(cfg.blocks_for(1_048_576), 65_536);
        assert_eq!(cfg.blocks_for(65_537), 4097);
        // MFlashKV §5.3: the deployed FP4 index form — 72 B per pooled
        // key (64 packed E2M1 + 8 E4M3 scales), 18 B/token/layer, 288 B
        // per 16-token block, 274 B/token/layer with the shared KV.
        assert_eq!(cfg.index_fp4_group().unwrap(), 16);
        assert_eq!(cfg.index_fp4_bytes_per_pooled_key().unwrap(), 72);
        assert_eq!(cfg.index_bytes_per_token_per_layer().unwrap(), 18);
        assert_eq!(cfg.index_page_bytes().unwrap(), 288);
        assert_eq!(cfg.kv_bytes_per_token_per_layer_deployed().unwrap(), 274);
        // Smaller geometry: the group degrades to the largest divisor.
        let small = Msa2Config { index_dim: 8, index_rotary_dim: 4, ..cfg.clone() };
        small.validate().unwrap();
        assert_eq!(small.index_fp4_group().unwrap(), 8);
        assert_eq!(small.index_fp4_bytes_per_pooled_key().unwrap(), 4 + 1);
    }

    #[test]
    fn validate_rejects_bad_fields() {
        assert!(Msa2Config::m4_default(0, 8).is_err());
        assert!(Msa2Config::m4_default(8, 0).is_err());
        // Odd rotary dim.
        assert!(Msa2Config { rotary_dim: 63, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Rotary wider than the head.
        assert!(Msa2Config { rotary_dim: 512, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Unaligned compression (3 does not divide 16).
        assert!(Msa2Config { compress_window: 3, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Zero lookahead.
        assert!(Msa2Config { lookahead: 0, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // GQA (kv_heads = 2) is out of scope: MSA2 is full MQA.
        assert!(Msa2Config { kv_heads: 2, q_heads: 128, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Forced blocks beyond the budget.
        assert!(Msa2Config { sink_blocks: 200, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Q/KV not integral.
        assert!(Msa2Config { q_heads: 96, kv_heads: 5, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Resident layers fewer than the lookahead distance (the first
        // m layers index from their own inputs AND keep their KV in
        // HBM — MFlashKV §5.2).
        assert!(Msa2Config { hbm_layers: 1, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
        // Odd index dim cannot pack FP4 nibbles.
        assert!(Msa2Config { index_dim: 7, ..Msa2Config::m4_default(8, 8).unwrap() }.validate().is_err());
    }
}
