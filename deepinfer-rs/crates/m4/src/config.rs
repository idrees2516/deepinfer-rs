//! Configuration and storage accounting for the M4 (MiniMax-M4) serving
//! lane — MSA2 (arXiv:2612.08765 §2.1) and MFlashKV (§3.3.2).
//!
//! The [`Msa2Config`] carries the M4 operating points verbatim from the
//! paper:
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
//!
//! ## Storage accounting (§3.1 / §3.3.2)
//!
//! At 8-bit precision the per-token per-layer KV footprint is the
//! 256-dim shared vector plus the 4×-compressed 128-dim index key:
//! `256 + 128/4 = 288` bytes. A 16-token block of the shared KV is
//! `16 × 256 = 4096` bytes — exactly one 4 KiB SSD page, eliminating
//! read amplification. The compressed index stays resident in HBM. At
//! the 1M-token context, 16-token blocks yield 65,536 candidates whose
//! block IDs fit in 16 bits — the packed-u32 TopK constraint
//! ([`Msa2Config::max_blocks`]).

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
    /// Rotary dims `d_R` of each main head (M4: 64); the value is the
    /// rotary-free tail `d_h - d_R`.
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
    /// RoPE base `theta`.
    pub rope_base: f64,
    /// Rotary pairing layout (modeling choice: rotate-half / "neox",
    /// the Llama/DeepSeek convention; the paper does not pin the
    /// pairing).
    pub rope_style: RopeStyle,
    /// Sink blocks always selected: the first block of the sequence
    /// (M4: 1).
    pub sink_blocks: usize,
    /// Local blocks always selected: the query's own block and the
    /// `local_blocks - 1` preceding it (M4: 1).
    pub local_blocks: usize,
    /// RoPE position cache size (positions `[0, max_position)`).
    pub max_position: usize,
}

impl Msa2Config {
    /// The M4 operating point for a model with the given hidden size
    /// (7168 in the paper, §4.2: 68 layers, first four dense, all
    /// attention layers MSA2 with the first two layers omitting
    /// lookahead).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] when `hidden_size`
    /// or `max_position` is zero.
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
    /// [`deepinfer_core::Error::InvalidArgument`] on a non-positive
    /// field, an odd rotary dim, `d_R > d_h`, `W` that does not divide
    /// `B_k` (the paper's aligned 4-per-16 layout), a `B_k` that
    /// cannot tile the pages, or `m == 0`.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_size >= 1,
            InvalidArgument,
            "hidden_size must be >= 1"
        );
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
        ensure!(
            self.rotary_dim % 2 == 0,
            InvalidArgument,
            "rotary_dim must be even (got {})",
            self.rotary_dim
        );
        ensure!(
            self.rotary_dim <= self.head_dim,
            InvalidArgument,
            "rotary_dim ({}) exceeds head_dim ({})",
            self.rotary_dim,
            self.head_dim
        );
        ensure!(
            self.index_heads >= 1,
            InvalidArgument,
            "index_heads must be >= 1"
        );
        ensure!(
            self.index_dim >= 1,
            InvalidArgument,
            "index_dim must be >= 1"
        );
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
        ensure!(
            self.block_size >= 1,
            InvalidArgument,
            "block_size must be >= 1"
        );
        ensure!(
            self.topk_blocks >= 1,
            InvalidArgument,
            "topk_blocks must be >= 1"
        );
        ensure!(
            self.compress_window >= 1,
            InvalidArgument,
            "compress_window must be >= 1"
        );
        ensure!(
            self.block_size % self.compress_window == 0,
            InvalidArgument,
            "compress_window ({}) must divide block_size ({}) — the paper's aligned 4-per-16 layout",
            self.compress_window,
            self.block_size
        );
        ensure!(
            self.lookahead >= 1,
            InvalidArgument,
            "lookahead must be >= 1 (M4: 2)"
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
        ensure!(
            self.max_position >= 1,
            InvalidArgument,
            "max_position must be >= 1"
        );
        ensure!(
            self.rope_base > 1.0,
            InvalidArgument,
            "rope_base must exceed 1.0"
        );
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

    /// Compressed index keys per 16-token block
    /// `B_k / W` (M4: 4).
    pub fn compressed_per_block(&self) -> usize {
        self.block_size / self.compress_window
    }

    /// The selected-token attention budget `k · B_k` (M4: 2048).
    pub fn attention_budget(&self) -> usize {
        self.topk_blocks * self.block_size
    }

    /// The packed-u32 TopK block-ID capacity: 16-bit block IDs
    /// (M4: 65,536 blocks = 1,048,576 tokens at `B_k = 16`).
    pub fn max_blocks(&self) -> usize {
        1usize << 16
    }

    /// Per-token per-layer KV bytes at 8-bit precision: the shared
    /// `d_h`-dim vector plus the `W`-compressed `d_I`-dim index key
    /// (M4: `256 + 32 = 288`).
    pub fn kv_bytes_per_token_per_layer(&self) -> usize {
        self.kv_heads * self.head_dim + self.index_dim / self.compress_window
    }

    /// Bytes of one paged KV block at 8-bit precision — one 4 KiB SSD
    /// page per `(layer, block)` (M4: `16 × 256 = 4096`).
    pub fn page_bytes(&self) -> usize {
        self.block_size * self.kv_heads * self.head_dim
    }

    /// Number of blocks covering `tokens` (rounded up).
    pub fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size)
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
    }

    #[test]
    fn validate_rejects_bad_fields() {
        assert!(Msa2Config::m4_default(0, 8).is_err());
        assert!(Msa2Config::m4_default(8, 0).is_err());
        // Odd rotary dim.
        assert!(Msa2Config {
            rotary_dim: 63,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // Rotary wider than the head.
        assert!(Msa2Config {
            rotary_dim: 512,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // Unaligned compression (3 does not divide 16).
        assert!(Msa2Config {
            compress_window: 3,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // Zero lookahead.
        assert!(Msa2Config {
            lookahead: 0,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // GQA (kv_heads = 2) is out of scope: MSA2 is full MQA.
        assert!(Msa2Config {
            kv_heads: 2,
            q_heads: 128,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // Forced blocks beyond the budget.
        assert!(Msa2Config {
            sink_blocks: 200,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
        // Q/KV not integral.
        assert!(Msa2Config {
            q_heads: 96,
            kv_heads: 5,
            ..Msa2Config::m4_default(8, 8).unwrap()
        }
        .validate()
        .is_err());
    }
}
