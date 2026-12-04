//! DSA lightning-indexer CPU benchmark — stage-level timing of the
//! indexer pipeline at prefill and decode shapes.
//!
//! ```text
//! cargo run -p deepinfer-dsa --release --example dsa_bench
//! ```
//!
//! Reports per-stage wall time (median of N iterations) for the score
//! stage (projections, thunder, conv, gate, norm-gain derivation) and the
//! selection stage, at three shapes:
//!
//! * `prefill-256` — chunked prefill (s_q = s_kv = 256);
//! * `decode-1x2048` — single-token decode into a 2048-row cache;
//! * `prefill-1024` — a bigger prefill for stage-share stability.
//!
//! The projection stage is measured by replicating the exact loops of
//! [`crate::indexer_scores`] (same `deepinfer_core::math::dot` calls,
//! same order), so its numbers add up against the end-to-end stage.

use deepinfer_core::math::dot;
use deepinfer_core::rng::Philox;
use deepinfer_dsa::{
    conv_scores, gate_and_combine_exponent, indexer_forward, indexer_scores, mscale, select_top_k,
    LightningIndexerConfig, LightningIndexerWeights,
};
use std::hint::black_box;
use std::time::Instant;

/// Median of a pre-timed sample (cheap, outliers trimmed by the median).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_ns<R, F: FnMut() -> R>(mut f: F, iters: usize) -> f64 {
    // Warmup.
    for _ in 0..(iters / 4).max(1) {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_nanos() as f64);
    }
    median(&mut times)
}

fn cfg_for(hidden: usize, index_dim: usize, topk: usize) -> LightningIndexerConfig {
    // index_dim = num_heads * head_dim; keep head_dim 64.
    let head_dim = 64usize;
    let num_heads = index_dim / head_dim;
    LightningIndexerConfig {
        hidden_size: hidden,
        num_heads,
        head_dim,
        block_size: 64,
        topk_tokens: topk,
        preselect_per_block: 8,
        quant_block: 2048,
        conv_kernels: vec![3, 7],
        extrapolation_window: None,
    }
}

fn run_case(name: &str, hidden: usize, index_dim: usize, topk: usize, s_q: usize, s_kv: usize) {
    let cfg = cfg_for(hidden, index_dim, topk);
    let mut rng = Philox::new(0xB3AC_0001, 1);
    let w = LightningIndexerWeights::from_config(&cfg, &mut rng);
    let qh: Vec<f32> = (0..s_q * hidden).map(|_| rng.next_f32() - 0.5).collect();
    let kh: Vec<f32> = (0..s_kv * hidden).map(|_| rng.next_f32() - 0.5).collect();

    // Iters: scale down for the big case so the whole bench stays fast.
    let iters = if s_q * s_kv > 300_000 { 3 } else { 7 };

    // --- stage: projections (replicated exactly from indexer_scores:
    // the 4-row-blocked loops) ---
    let proj_blocked =
        |w: &[f32], x: &[f32], n: usize, cols: usize, rows: usize, out: &mut Vec<f32>| {
            for t in 0..n {
                let xr = &x[t * cols..t * cols + cols];
                let or_ = &mut out[t * rows..t * rows + rows];
                let mut r = 0usize;
                while r + 4 <= rows {
                    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0, 0.0, 0.0);
                    let (w0, w1, w2, w3) = (
                        &w[r * cols..r * cols + cols],
                        &w[(r + 1) * cols..(r + 2) * cols],
                        &w[(r + 2) * cols..(r + 3) * cols],
                        &w[(r + 3) * cols..(r + 4) * cols],
                    );
                    for u in 0..cols {
                        let xv = xr[u];
                        a0 += w0[u] * xv;
                        a1 += w1[u] * xv;
                        a2 += w2[u] * xv;
                        a3 += w3[u] * xv;
                    }
                    or_[r] = a0;
                    or_[r + 1] = a1;
                    or_[r + 2] = a2;
                    or_[r + 3] = a3;
                    r += 4;
                }
                while r < rows {
                    or_[r] = dot(&w[r * cols..r * cols + cols], xr);
                    r += 1;
                }
            }
        };
    let proj = || {
        let mut q = vec![0.0f32; s_q * index_dim];
        proj_blocked(&w.wq, &qh, s_q, hidden, index_dim, &mut q);
        let mut k = vec![0.0f32; s_kv * index_dim];
        proj_blocked(&w.wk, &kh, s_kv, hidden, index_dim, &mut k);
        let mut hw = vec![0.0f32; s_q * cfg.num_heads];
        proj_blocked(&w.weights_proj, &q, s_q, index_dim, cfg.num_heads, &mut hw);
        (q, k, hw)
    };

    // Shared branch inputs for thunder/conv/gate timing.
    let (q, k, hw) = proj();
    let gain = deepinfer_dsa::conv_norm_gain_from_wk(&w.wk, index_dim, hidden);

    let t_proj = bench_ns(|| black_box(proj()).0.len(), iters);
    let t_gain = bench_ns(
        || {
            black_box(deepinfer_dsa::conv_norm_gain_from_wk(
                &w.wk, index_dim, hidden,
            ))
            .len()
        },
        iters,
    );
    let t_thunder = bench_ns(
        || {
            black_box(deepinfer_dsa::thunder_scores(
                black_box(&q),
                black_box(&k),
                black_box(&hw),
                s_q,
                s_kv,
                cfg.num_heads,
                cfg.head_dim,
                cfg.quant_block,
                true,
            ))
            .unwrap()
            .len()
        },
        iters,
    );
    let t_conv = bench_ns(
        || {
            black_box(conv_scores(
                black_box(&q),
                black_box(&k),
                s_q,
                s_kv,
                index_dim,
                &w.conv_weights,
                &gain,
                true,
            ))
            .unwrap()
            .len()
        },
        iters,
    );
    // Gate blend in isolation: clone the branch matrices (the clone is
    // memcpy and counted separately), then time only the blend.
    let th0 = deepinfer_dsa::thunder_scores(
        &q,
        &k,
        &hw,
        s_q,
        s_kv,
        cfg.num_heads,
        cfg.head_dim,
        cfg.quant_block,
        true,
    )
    .unwrap();
    let cv0 = conv_scores(&q, &k, s_q, s_kv, index_dim, &w.conv_weights, &gain, true).unwrap();
    let t_gate = bench_ns(
        || {
            let mut th = th0.clone();
            let cv = cv0.clone();
            black_box(
                gate_and_combine_exponent(&qh, s_q, hidden, &w.gate_proj, &mut th, &cv, 1.0)
                    .is_ok(),
            );
        },
        iters,
    );
    let t_clone = bench_ns(|| black_box((th0.clone(), cv0.clone())).0.len(), iters);
    let t_gate = t_gate - t_clone;
    let scores = indexer_scores(&w, &cfg, &qh, &kh, s_q, s_kv, 1.0).unwrap();
    let t_select = bench_ns(
        || black_box(select_top_k(black_box(&scores), s_q, s_kv, &cfg).unwrap()).len(),
        iters,
    );
    let t_full = bench_ns(
        || black_box(indexer_scores(&w, &cfg, &qh, &kh, s_q, s_kv, 1.0).unwrap()).len(),
        iters,
    );
    let t_fwd = bench_ns(
        || black_box(indexer_forward(&w, &cfg, &qh, &kh, s_q, s_kv).unwrap()).len(),
        iters,
    );

    let us = |ns: f64| ns / 1000.0;
    let sum = t_proj + t_gain + t_thunder + t_conv + t_gate;
    println!("--- {name} (hidden {hidden}, idx {index_dim}, s_q {s_q}, s_kv {s_kv}) ---");
    println!(
        "  projections : {:>10.1} us  ({:4.1}%)",
        us(t_proj),
        100.0 * t_proj / t_full
    );
    println!(
        "  gain-derive : {:>10.1} us  ({:4.1}%)",
        us(t_gain),
        100.0 * t_gain / t_full
    );
    println!(
        "  thunder     : {:>10.1} us  ({:4.1}%)",
        us(t_thunder),
        100.0 * t_thunder / t_full
    );
    println!(
        "  conv        : {:>10.1} us  ({:4.1}%)",
        us(t_conv),
        100.0 * t_conv / t_full
    );
    println!(
        "  gate-blend  : {:>10.1} us  ({:4.1}%)",
        us(t_gate),
        100.0 * t_gate / t_full
    );
    println!("  (stage sum) : {:>10.1} us", us(sum));
    println!(
        "  select      : {:>10.1} us  ({:4.1}%)",
        us(t_select),
        100.0 * t_select / t_full
    );
    println!("  scores e2e  : {:>10.1} us", us(t_full));
    println!(
        "  forward e2e : {:>10.1} us  (mscale({topk}) = {:.4})",
        us(t_fwd),
        mscale(topk)
    );
}

fn main() {
    println!("DSA lightning-indexer CPU benchmark (median of runs)\n");
    run_case("prefill-256", 512, 512, 128, 256, 256);
    run_case("decode-1x2048", 512, 512, 128, 1, 2048);
    run_case("prefill-1024", 512, 512, 128, 1024, 1024);
}
