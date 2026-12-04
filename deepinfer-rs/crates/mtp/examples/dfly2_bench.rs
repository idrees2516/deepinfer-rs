//! DFly2 block-drafter benchmark: block-parallel drafting that
//! **shares the target's KV and index** (arXiv:2611.34776) vs the
//! DFlash block drafter projecting its own context — the sharing
//! property this bench measures on the CPU golden reference (the
//! drafter reads borrowed target rows and keeps no cache of its own;
//! the device engines realize the same property as fused reads, and
//! as the ~1.73x request capacity the paper reports at 32K).
//!
//! ```text
//! cargo run --release -p deepinfer-mtp --example dfly2_bench [-- hidden vocab layers keys k rounds]
//! ```

use std::time::Instant;

use deepinfer_core::rng::Philox;
use deepinfer_mtp::dfly2::{
    Dfly2Config, Dfly2Conv, Dfly2Drafter, Dfly2Selector, Dfly2TieredHead, Selection, TargetKv,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let hidden: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(256);
    let vocab: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(1024);
    let layers: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(2);
    let keys: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(512);
    let k: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(8);
    let rounds: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(200);
    let k = k.max(1);

    let cfg = Dfly2Config {
        hidden: hidden.max(2),
        vocab,
        draft_layers: layers.max(1),
        kv_width: (hidden.max(2) + 32).min(2048),
        target_hidden: hidden.max(2),
        conv: Dfly2Conv {
            taps: 3,
            group_size: 4,
        },
        selector: Dfly2Selector {
            rank: 8,
            top_k: 4,
            svd_rank: None,
        },
        head: Dfly2TieredHead {
            hi_dim: 16,
            lo_dim: 64.min(vocab),
        },
        candidates: 32,
        window: 0,
        rope_base: 10_000.0,
    };
    cfg.validate().expect("config");

    let mut rng = Philox::new(0xDF12, 7);
    let drafter = Dfly2Drafter::from_config(cfg, &mut rng).expect("drafter");
    let h = cfg.hidden;

    // The target's shared caches: one KV pool per drafter layer
    // (borrowed by every round — the sharing claim) and a one-step
    // early selection over its newest keys.
    let pools: Vec<Vec<f32>> = (0..cfg.draft_layers)
        .map(|l| {
            let rows = keys + 64 + l;
            (0..rows * cfg.kv_width)
                .map(|i| ((i % 97) as f32) * 0.002 - 0.09 + l as f32)
                .collect()
        })
        .collect();
    let anchor = (pools[0].len() / cfg.kv_width - 1) as u32;
    let selections: Vec<Vec<u32>> = (0..cfg.draft_layers)
        .map(|l| {
            let rows = pools[l].len() / cfg.kv_width;
            (0..keys)
                .map(|i| anchor - ((i as u32) % (rows as u32).min(anchor + 1)))
                .collect()
        })
        .collect();
    let embedding: Vec<f32> = (0..vocab * h)
        .map(|i| ((i % 89) as f32) * 0.001 - 0.04)
        .collect();
    let anchor_hidden: Vec<f32> = (0..cfg.target_hidden)
        .map(|i| (i as f32) * 0.003 - 0.2)
        .collect();

    // Warm-up + timed rounds.
    let run = |anchor_token: u32| {
        let kvs: Vec<TargetKv<'_>> = pools
            .iter()
            .map(|p| TargetKv::new(p, cfg.kv_width).unwrap())
            .collect();
        let sels: Vec<Selection<'_>> = selections
            .iter()
            .map(|s| Selection {
                anchor,
                positions: s,
            })
            .collect();
        drafter
            .draft_block(
                &embedding,
                anchor_token,
                &anchor_hidden,
                &kvs,
                &sels,
                k.max(1),
            )
            .unwrap()
    };
    for r in 0..2 {
        let _ = run((r as u32) % 8);
    }
    let t0 = Instant::now();
    let mut accepted_logits = 0usize;
    for r in 0..rounds {
        let drafts = run((r as u32) % 8);
        accepted_logits += drafts.len();
    }
    let dt = t0.elapsed();
    println!("dfly2 draft: {layers} layers x {keys} shared keys, block k={k}, {rounds} rounds");
    println!(
        "  total: {:.1?}  per round: {:.1?}  ({accepted_logits} drafted tokens)",
        dt,
        dt / rounds.max(1) as u32
    );
}
