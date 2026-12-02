//! E1 energy-lane overhead benchmark: the NLL energy pass over a
//! vocabulary-sized row — the whole per-token cost the lane adds
//! (one stabilizing max pass + one exp-sum pass; the sampling argmax
//! itself is the baseline the engine already pays).
//!
//! ```text
//! cargo run --release -p deepinfer-core --example energy_bench [-- vocab iters]
//! ```

use deepinfer_core::energy::{EnergyHead, NllEnergy};
use deepinfer_core::rng::Philox;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let vocab: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(129_280);
    let iters: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(10_000);

    let mut rng = Philox::new(0xE4E1, 1);
    let mut row = vec![0.0f32; vocab];
    rng.fill_normal(&mut row);
    let token = 42u32;

    // Warmup.
    for _ in 0..100 {
        let _ = NllEnergy.energy(&row, token).unwrap();
    }

    let t0 = Instant::now();
    let mut acc = 0.0f64;
    for _ in 0..iters {
        acc += NllEnergy.energy(&row, token).unwrap();
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("vocab={vocab} iters={iters}: {us:.2} us/energy-pass (sum check {acc:.3})");
}
