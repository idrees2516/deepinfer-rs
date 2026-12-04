//! TALA CPU benchmark — stage-level timing of the shared-base +
//! compact-stage pipeline at the paper's fixed-depth operating points,
//! plus the persistent-storage accounting table.
//!
//! ```text
//! cargo run -p deepinfer-dsa --release --example tala_bench
//! ```
//!
//! Reports per-stage wall time (median of N iterations):
//!
//! * `base-write` — one token-anchored base row (Eq. 13);
//! * `stage-write` — one layer execution's stage row (Eq. 10);
//! * `pos-write` — one rotated positional key (A.1);
//! * `decode-T` — the reader's additive K/V decode over a T-row history
//!   (Eq. 14);
//! * `attn-T` — one full-history layer-execution attention (decode
//!   query over a T-row cache);
//! * `attn-swa-T` — the global–local variant (global + w-token local
//!   window through one softmax).
//!
//! The storage table prints the paper's Table 5/Table 6 anchors from
//! the accounting functions (regression-tested in [`crate::tala`]).

use deepinfer_core::rng::Philox;
use deepinfer_dsa::{
    compression_ratio, global_local_bytes_per_token_per_layer,
    grouped_bytes_per_token, lt_mla_bytes_per_token_per_layer,
    lpt_mla_bytes_per_token_per_layer, tala_attention, tala_rope,
    vanilla_lt_bytes_per_token_per_layer, TalaCache, TalaConfig, TalaWeights, TokenContext,
};
use std::time::Instant;

/// Median of a pre-timed sample (cheap, outliers trimmed by the median).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_ns<R, F: FnMut() -> R>(mut f: F, iters: usize) -> f64 {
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

/// A small but real geometry (the fixed-depth preset shrunk 4x for a
/// fast bench: L=18 stays, hidden 288, 18 heads x 16, base 176,
/// stage 44 — the same 4:1 base:stage ratio).
fn bench_cfg() -> TalaConfig {
    let mut cfg = TalaConfig::fixed_depth_looped();
    cfg.hidden = 288;
    cfg.num_heads = 18;
    cfg.head_dim = 16;
    cfg.base_dim = 176;
    cfg.stage_dim = 44;
    cfg.validate().unwrap();
    cfg
}

fn main() {
    let cfg = bench_cfg();
    let mut rng = Philox::new(2026, 11);
    let w = TalaWeights::from_config(&cfg, &mut rng);
    let rope = tala_rope(&cfg, 8192).unwrap();
    let hidden_row = |rng: &mut Philox| {
        let mut v = vec![0.0f32; cfg.hidden];
        rng.fill_uniform(&mut v, -1.0, 1.0);
        v
    };
    let mut rng = Philox::new(7, 3);
    let embedding = hidden_row(&mut rng);

    // ---- Writer stages (per token / per layer execution) ----
    let ctx = TokenContext {
        token_id: 42,
        prev_token_id: TokenContext::BOS_SENTINEL,
        embedding: &embedding,
        prev: [&[], &[], &[]],
    };
    let mut base = vec![0.0f32; cfg.base_dim];
    let t = bench_ns(
        || {
            deepinfer_dsa::tala::write_base(&w, &cfg, &ctx, &mut base).unwrap();
        },
        2048,
    );
    println!("base-write          {:>10.0} ns  ({} dims)", t, cfg.base_dim);

    let mut stage = vec![0.0f32; cfg.stage_dim];
    let t = bench_ns(
        || {
            deepinfer_dsa::tala::write_stage(&w, &cfg, 0, 0, &embedding, &mut stage).unwrap();
        },
        2048,
    );
    println!("stage-write         {:>10.0} ns  ({} dims)", t, cfg.stage_dim);

    // ---- A full-history cache at T = 512 / 2048 ----
    for t_rows in [512usize, 2048] {
        let mut rng = Philox::new(11 + t_rows as u64, 5);
        let mut cache = TalaCache::new(&cfg).unwrap();
        // The token-parallel write protocol (base rows first, then
        // recursion-major banks) — the same path prefill takes.
        let banks: Vec<Vec<f32>> = (0..cfg.num_layers * cfg.recursions)
            .map(|_| {
                let mut v = vec![0.0f32; t_rows * cfg.hidden];
                rng.fill_uniform(&mut v, -1.0, 1.0);
                v
            })
            .collect();
        let e0: Vec<f32> = banks[0][..cfg.hidden].to_vec();
        let doc_start = TokenContext {
            token_id: 0,
            prev_token_id: TokenContext::BOS_SENTINEL,
            embedding: &e0,
            prev: [&[], &[], &[]],
        };
        cache.write_token_base(&w, &cfg, &doc_start).unwrap();
        for j in 1..t_rows {
            let e = banks[0][j * cfg.hidden..(j + 1) * cfg.hidden].to_vec();
            let ctx = TokenContext {
                token_id: j as u32,
                prev_token_id: (j - 1) as u32,
                embedding: &e,
                prev: [&banks[0][(j - 1) * cfg.hidden..j * cfg.hidden], &[], &[]],
            };
            cache.write_token_base(&w, &cfg, &ctx).unwrap();
        }
        for l in 0..cfg.num_layers {
            for r in 0..cfg.recursions {
                let bank = &banks[l * cfg.recursions + r];
                for j in 0..t_rows {
                    cache
                        .write_stage(&w, &cfg, l, r, j, &bank[j * cfg.hidden..(j + 1) * cfg.hidden])
                        .unwrap();
                    if r == 0 {
                        cache
                            .write_pos(
                                &w,
                                &cfg,
                                &rope,
                                l,
                                j,
                                &bank[j * cfg.hidden..(j + 1) * cfg.hidden],
                            )
                            .unwrap();
                    }
                }
            }
        }
        // Decode query: one layer execution, one query (the decode hot
        // path).
        let hq = banks[1 * cfg.recursions + 1][(t_rows - 1) * cfg.hidden..].to_vec();
        let mut out = vec![0.0f32; cfg.hidden];
        let t = bench_ns(
            || {
                tala_attention(&w, &cfg, &rope, &cache, 1, 1, &hq, 1, &mut out).unwrap();
            },
            32,
        );
        println!(
            "attn-{t_rows:<5}          {t:>10.0} ns  (1 query, full-history bank decode + softmax)"
        );
    }

    // ---- The global-local variant (w = 64) ----
    let mut swa_cfg = bench_cfg();
    swa_cfg.local_window = Some(64);
    swa_cfg.validate().unwrap();
    let w_swa = TalaWeights::from_config(&swa_cfg, &mut Philox::new(2026, 11));
    let t_rows = 2048usize;
    let mut rng = Philox::new(99, 7);
    let mut cache = TalaCache::new(&swa_cfg).unwrap();
    let banks: Vec<Vec<f32>> = (0..swa_cfg.num_layers * swa_cfg.recursions)
        .map(|_| {
            let mut v = vec![0.0f32; t_rows * swa_cfg.hidden];
            rng.fill_uniform(&mut v, -1.0, 1.0);
            v
        })
        .collect();
    for j in 0..t_rows {
        let e = banks[0][j * swa_cfg.hidden..(j + 1) * swa_cfg.hidden].to_vec();
        let ctx = TokenContext {
            token_id: j as u32,
            prev_token_id: j.saturating_sub(1) as u32,
            embedding: &e,
            prev: [if j > 0 {
                &banks[0][(j - 1) * swa_cfg.hidden..j * swa_cfg.hidden]
            } else {
                &[]
            }, &[], &[]],
        };
        cache.write_token_base(&w_swa, &swa_cfg, &ctx).unwrap();
    }
    for l in 0..swa_cfg.num_layers {
        let bank = &banks[l * swa_cfg.recursions];
        for j in 0..t_rows {
            cache
                .write_stage(&w_swa, &swa_cfg, l, 0, j, &bank[j * swa_cfg.hidden..(j + 1) * swa_cfg.hidden])
                .unwrap();
            cache
                .write_pos(&w_swa, &swa_cfg, &rope, l, j, &bank[j * swa_cfg.hidden..(j + 1) * swa_cfg.hidden])
                .unwrap();
        }
        for r in 1..swa_cfg.recursions {
            let bank = &banks[l * swa_cfg.recursions + r];
            for j in 0..t_rows {
                cache
                    .write_local_kv(
                        &w_swa,
                        &swa_cfg,
                        &rope,
                        l,
                        r,
                        j,
                        &bank[j * swa_cfg.hidden..(j + 1) * swa_cfg.hidden],
                    )
                    .unwrap();
            }
        }
    }
    let hq = banks[1 * swa_cfg.recursions + 1][(t_rows - 1) * swa_cfg.hidden..].to_vec();
    let mut out = vec![0.0f32; swa_cfg.hidden];
    let t = bench_ns(
        || {
            tala_attention(&w_swa, &swa_cfg, &rope, &cache, 1, 1, &hq, 1, &mut out).unwrap();
        },
        32,
    );
    println!(
        "attn-swa-{t_rows}     {t:>10.0} ns  (global + 64-token local window, one softmax)"
    );

    // ---- Storage accounting (paper Table 5 / Table 6 anchors) ----
    println!("\nPersistent BF16 KV storage (paper anchors, whole-model B/token):");
    let fixed = TalaConfig::fixed_depth_looped();
    let gl = TalaConfig::global_local();
    let d = fixed.num_heads * fixed.head_dim;
    let vanilla = vanilla_lt_bytes_per_token_per_layer(4, d, 32, 2) * 18.0;
    let tala = grouped_bytes_per_token(&fixed, 2);
    let swa = global_local_bytes_per_token_per_layer(&gl, 4096, d, 2) * 18.0;
    println!(
        "  vanilla-LT (R=4, d=1152):  {vanilla:>10.1}  (Table 6: 332,928)"
    );
    println!(
        "  LT-MLA (R=4, d_c=160):     {:>10.1}  per layer (Table 6: 1,536.000)",
        lt_mla_bytes_per_token_per_layer(4, 160, 32, 2)
    );
    println!(
        "  LPT-MLA (d_c*=736):        {:>10.1}  per layer (Table 6: 1,536.000)",
        lpt_mla_bytes_per_token_per_layer(736, 32, 2)
    );
    println!(
        "  TALA (704/176, L=18, R=4): {tala:>10.1}  ({:.2}x vs vanilla-LT; paper: ~12x)",
        compression_ratio(vanilla, tala)
    );
    println!(
        "  TALA+SWA (1088/272, w=64): {swa:>10.1}  ({:.2}x vs vanilla-LT; paper: 19.51x)",
        compression_ratio(vanilla, swa)
    );
    println!("\nSharing-span sweep (L=12, R=4, 448/112; Table 5):");
    for (g, want) in [(1, 22272.0), (2, 16896.0), (4, 14208.0), (6, 13312.0), (12, 12416.0)] {
        let cfg5 = TalaConfig {
            group_size: g,
            ..TalaConfig::looped_sweep()
        };
        println!(
            "  G={g:<2} {:>10.1} B/token (Table 5: {want})",
            grouped_bytes_per_token(&cfg5, 2)
        );
    }
}
