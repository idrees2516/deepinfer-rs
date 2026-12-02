//! Distribution-guardrail benchmark: the SOL double-sliced distance and
//! the representation-space MMD at realistic evaluation sizes (the D5
//! profiling lane; the SOL estimator collapses the per-direction
//! sequence means into two centroid vectors, so its cost is linear in
//! the sequences per direction, not per (direction, GP, sequence)).
//!
//! ```text
//! cargo run --release -p deepinfer-core --example dists_bench \
//!     [-- sequences tokens dim directions gps grid]
//! ```

use deepinfer_core::dists::{mmd_rbf, sol_distance, SolParams};
use deepinfer_core::rng::Philox;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let seqs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(32);
    let tokens: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(256);
    let dim: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(2048);
    let directions: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(16);
    let gps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(16);
    let grid: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(64);

    let params = SolParams {
        directions,
        gp_samples: gps,
        grid,
        gp_lengthscale: 0.25,
    };

    // Two feature distributions: b is a shifted variant of a.
    let make = |seed: u64, shift: f32| -> Vec<Vec<Vec<f32>>> {
        let mut r = Philox::new(seed, 1);
        (0..seqs)
            .map(|_| {
                (0..tokens)
                    .map(|_| {
                        let mut t = vec![0.0f32; dim];
                        r.fill_normal(&mut t);
                        t[0] += shift;
                        t
                    })
                    .collect()
            })
            .collect()
    };
    let a = make(11, 0.0);
    let b = make(12, 1.0);
    let refs_a: Vec<&[Vec<f32>]> = a.iter().map(|s| s.as_slice()).collect();
    let refs_b: Vec<&[Vec<f32>]> = b.iter().map(|s| s.as_slice()).collect();

    // SOL.
    let mut rng = Philox::new(0xD15, 1);
    let t0 = Instant::now();
    let sol = sol_distance(&refs_a, &refs_b, &params, &mut rng).unwrap();
    let sol_us = t0.elapsed().as_secs_f64() * 1e6;

    // MMD (token-level pooled features, capped for runtime: every
    // observation pairs with every other — O(m^2) in the pooled count).
    let mmd_take = 1024.min(tokens * seqs);
    let pool = |d: &Vec<Vec<Vec<f32>>>| -> Vec<Vec<f32>> {
        d.iter()
            .flat_map(|s| s.iter())
            .take(mmd_take)
            .cloned()
            .collect()
    };
    let pa = pool(&a);
    let pb = pool(&b);
    let ra: Vec<&[f32]> = pa.iter().map(|s| s.as_slice()).collect();
    let rb: Vec<&[f32]> = pb.iter().map(|s| s.as_slice()).collect();
    let t1 = Instant::now();
    let mmd = mmd_rbf(&ra, &rb).unwrap();
    let mmd_us = t1.elapsed().as_secs_f64() * 1e6;

    println!("seqs={seqs} tokens={tokens} dim={dim} directions={directions} gps={gps} grid={grid}");
    println!("SOL  : {sol:9.6}   {sol_us:9.1} us/call  ({mmd_take} pooled obs for MMD)");
    println!("MMD  : {mmd:9.6}   {mmd_us:9.1} us/call");
}
