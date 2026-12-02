//! DFlash block-drafter benchmark: parallel block drafting vs the
//! DSpark sequential chain at the same serve anchor (D1 profiling lane).
//!
//! ```text
//! cargo run --release -p deepinfer-mtp --example block_bench [-- hidden vocab layers k rounds]
//! ```
//!
//! The chain drafter pays one MTP-module forward per draft token; the
//! block drafter pays one block forward per round (its per-position
//! FLOPs are the same order; the reference's wall-clock win comes from
//! the single fused forward — the property this bench measures on the
//! CPU golden reference — and from device-side parallelism, which the
//! GPU engines realize on top of the same acceptance path).

use deepinfer_core::rng::Philox;
use deepinfer_mtp::{
    BlockDrafter, BlockDrafterConfig, BlockKnobs, DraftModel, MtpConfig, NextNetDraft,
};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let hidden: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(256);
    let vocab: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(1024);
    let layers: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(2);
    let k: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(8);
    let rounds: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(200);
    let k = k.max(1);

    let mut rng = Philox::new(0xBE4C, 1);

    // The DSpark chain drafter (MTP module).
    let mtp_cfg = MtpConfig {
        hidden,
        vocab,
        draft_len: k,
    };
    let mut chain = NextNetDraft::from_config(&mtp_cfg, &mut rng);
    let hidden_state: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.001 - 0.1).collect();

    // The DFlash block drafter (same widths, two layers).
    let block_cfg = BlockDrafterConfig {
        hidden,
        vocab,
        draft_layers: layers,
        context_layers: 1,
    };
    let block = BlockDrafter::from_config(&block_cfg, BlockKnobs::default(), &mut rng).unwrap();
    let ctx = [vec![0.05f32; hidden]];
    let ctx_rows: Vec<&[f32]> = ctx.iter().map(|r| r.as_slice()).collect();

    // Warmup (also pins the shapes).
    let mut anchor = 7u32;
    for _ in 0..4 {
        let _ = chain.draft_step(anchor, &hidden_state).unwrap();
        let d = block
            .draft_block(&chain.embedding, anchor, &ctx_rows, k)
            .unwrap();
        anchor = d[0].token;
    }

    // Chain: k sequential forwards per round.
    let t0 = Instant::now();
    let mut chain_tokens = 0usize;
    for _ in 0..rounds {
        let mut last = anchor;
        for _ in 0..k {
            let d = chain.draft_step(last, &hidden_state).unwrap();
            last = d.token;
            chain_tokens += 1;
        }
    }
    let chain_us = t0.elapsed().as_secs_f64() * 1e6 / rounds as f64;

    // Block: one forward per round.
    let t1 = Instant::now();
    let mut block_tokens = 0usize;
    for _ in 0..rounds {
        let d = block
            .draft_block(&chain.embedding, anchor, &ctx_rows, k)
            .unwrap();
        block_tokens += d.len();
    }
    let block_us = t1.elapsed().as_secs_f64() * 1e6 / rounds as f64;

    println!("hidden={hidden} vocab={vocab} layers={layers} k={k} rounds={rounds}");
    println!(
        "chain : {chain_us:9.1} us/round  {:8.1} us/token  ({chain_tokens} tokens)",
        chain_us / k as f64
    );
    println!(
        "block : {block_us:9.1} us/round  {:8.1} us/token  ({block_tokens} tokens)",
        block_us / k as f64
    );
    println!(
        "round wall-clock ratio chain/block: {:.2}x (single-forward property)",
        chain_us / block_us
    );
}
