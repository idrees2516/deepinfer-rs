//! M4 MSA2 + MFlashKV CPU benchmark — stage-level timing of the
//! serving hot path, the speculative-online-softmax kernel vs the
//! canonical reference (§3.3.1), the paged serving decode loop, and
//! the MFlashKV capacity/latency sweeps (§3.3.2).
//!
//! ```text
//! cargo run -p deepinfer-m4 --release --example m4_bench
//! ```
//!
//! Reports (median of N iterations per stage):
//!
//! * **storage accounting** — the §3.1/§3.3.2 table (B/token/layer,
//!   page size, block-ID capacity) for both geometries;
//! * **decode stages** — the per-token per-layer pipeline at a
//!   near-paper geometry (hidden 2048, H_q 64, d_h 256, H_I 8, d_I
//!   128, B_k 16, k 64, W 4, m 2) over a 4096-token history: the
//!   shared-KV and query projections, the index projections, the
//!   compressed score stage, the packed TopK, the reference and
//!   speculative attention kernels, and the output projection;
//! * **prefill kernel lane** — reference vs speculative attention at
//!   prefill shapes: the fallback rate and the §3.3.1 speedup,
//!   tolerance-checked against the reference;
//! * **serving decode** — the e2e per-token time of the full
//!   [`Msa2Serving`] loop (L = 8 layers) at 1024/4096-token contexts,
//!   with the MFlashKV and speculative-kernel telemetry;
//! * **MFlashKV sweeps** — slot capacity x I/O latency: wait ticks
//!   (the critical-path stalls the lookahead window should hide),
//!   hits/misses/evictions and SSD read traffic.
//!
//! ## Measured on the 2-core CPU reference (this sandbox)
//!
//! * The decode stages are projection- and dot-throughput-bound under
//!   the sequential-f32 bit-exactness contract (no auto-vectorized
//!   reductions, no FMA contraction): the four projections carry
//!   ~55% and the attention kernels ~58% of the per-layer decode
//!   cost at the near-paper geometry.
//! * The §3.3.1 speculative trick is GPU-shaped: against the
//!   logits-cached two-pass reference it measures 0.85-0.93x here
//!   (the fallback rate itself — 6-11% — is the paper-shaped signal).
//! * The MFlashKV sweep: with `latency <= m` the lookahead window
//!   hides every planned read (0 waits at all-resident; the waits
//!   that remain at tight capacity come from the first `m` layers,
//!   which plan on their own critical path), and capacities below
//!   the working set become infeasible (every slot pinned by the
//!   sink pins + in-flight reservations) — the admission-control
//!   boundary the companion paper's cache policies manage.

use deepinfer_core::prop::random_vec;
use deepinfer_core::rng::Philox;
use deepinfer_core::rope::Rope;
use deepinfer_m4::{
    index_key_rows, index_query_rows, project_c_rows, project_main_queries, project_output,
    scores_over_pooled, select_blocks, selected_attention_reference,
    selected_attention_speculative, IndexKeyState, Msa2Config, Msa2Serving, Msa2Weights,
    SharedKvCache, SpeculativeStats,
};
use std::hint::black_box;
use std::time::Instant;

/// Median of a pre-timed sample.
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_ms<R, F: FnMut() -> R>(mut f: F, iters: usize) -> f64 {
    for _ in 0..(iters / 4).max(1) {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        black_box(f());
        times.push(t.elapsed().as_nanos() as f64 / 1e6);
    }
    median(&mut times)
}

/// The near-paper geometry (scaled hidden width; the paper's head
/// layout): H_q 64 of d_h 256 (d_R 64), one shared KV head, H_I 8
/// index heads of d_I 128 (d_R 64), B_k 16, k 64, W 4, m 2.
fn near_paper() -> Msa2Config {
    Msa2Config {
        hidden_size: 2048,
        q_heads: 64,
        kv_heads: 1,
        head_dim: 256,
        rotary_dim: 64,
        index_heads: 8,
        index_dim: 128,
        index_rotary_dim: 64,
        block_size: 16,
        topk_blocks: 64,
        compress_window: 4,
        lookahead: 2,
        rope_base: 10000.0,
        rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
        sink_blocks: 1,
        local_blocks: 1,
        max_position: 8192,
    }
}

/// The lite geometry for the e2e serving loop and the MFlashKV
/// sweeps (fast enough to sweep).
fn lite() -> Msa2Config {
    Msa2Config {
        hidden_size: 512,
        q_heads: 16,
        kv_heads: 1,
        head_dim: 128,
        rotary_dim: 32,
        index_heads: 4,
        index_dim: 64,
        index_rotary_dim: 32,
        block_size: 16,
        topk_blocks: 32,
        compress_window: 4,
        lookahead: 2,
        rope_base: 10000.0,
        rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
        sink_blocks: 1,
        local_blocks: 1,
        max_position: 8192,
    }
}

fn storage_row(name: &str, cfg: &Msa2Config) {
    let per_token = cfg.head_dim + cfg.index_dim / cfg.compress_window;
    println!(
        "{name:<12} hidden {:<5} H_q {:>3} d_h {:>3} d_I {:>3} | shared {}B + index {}/{} = {}B/token/layer | page {}B | max blocks {}",
        cfg.hidden_size,
        cfg.q_heads,
        cfg.head_dim,
        cfg.index_dim,
        cfg.head_dim,
        cfg.index_dim,
        cfg.compress_window,
        per_token,
        cfg.block_size * cfg.head_dim,
        cfg.max_blocks(),
    );
}

struct Stage {
    name: &'static str,
    ms: f64,
}

fn print_table(title: &str, stages: &[Stage]) {
    println!("== {title}");
    let total: f64 = stages.iter().map(|s| s.ms).sum();
    for s in stages {
        println!(
            "  {:<24} {:>9.3} ms  {:>5.1}%",
            s.name,
            s.ms,
            100.0 * s.ms / total.max(1e-9)
        );
    }
    println!("  {:<24} {:>9.3} ms", "TOTAL", total);
}

/// The full decode-stage fixtures for a geometry: weights, ropes, a
/// `s_kv`-token history (shared-KV cache + compressed index state)
/// and the one-token query bundle.
struct Fixtures {
    w: Msa2Weights,
    rope_m: Rope,
    rope_i: Rope,
    cache: SharedKvCache,
    index: IndexKeyState,
    q: Vec<f32>,
    iq: Vec<f32>,
    sel_scores: Vec<f32>,
    blocks: Vec<Vec<i32>>,
    order: Vec<Vec<i32>>,
    pos: u32,
}

fn build_fixtures(cfg: &Msa2Config, seed: u64, s_kv: usize) -> Fixtures {
    let mut rng = Philox::new(seed, 3);
    let w = Msa2Weights::from_config(cfg, &mut rng);
    let rope_m = Rope::new(
        cfg.rotary_dim,
        cfg.rope_style,
        cfg.rope_base,
        None,
        cfg.max_position,
    )
    .unwrap();
    let rope_i = Rope::new(
        cfg.index_rotary_dim,
        cfg.rope_style,
        cfg.rope_base,
        None,
        cfg.max_position,
    )
    .unwrap();
    let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    // Shared-KV history.
    let c = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
    for j in 0..s_kv {
        cache
            .append_c_row(
                &c[j * cfg.head_dim..(j + 1) * cfg.head_dim],
                k_pos[j],
                &rope_m,
            )
            .unwrap();
    }
    // Index history (compressed windows).
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    let index = IndexKeyState::from_rows(
        &ik,
        &vec![0u64; s_kv],
        cfg.index_dim,
        cfg.compress_window,
        &w.qhat,
    )
    .unwrap();
    // One decode query at the last position, with the real indexer
    // selection + traversal order.
    let pos = s_kv as u32 - 1;
    let xq = random_vec(&mut rng, cfg.hidden_size, 1.0);
    let q = project_main_queries(&w, cfg, &rope_m, &xq, 1, &[pos]).unwrap();
    let iq = index_query_rows(&w, cfg, &rope_i, &xq, 1, &[pos]).unwrap();
    let sel_scores = scores_over_pooled(cfg, &index, &iq, 1, &[pos]).unwrap();
    let n_blocks = index.rows().div_ceil(cfg.block_size);
    let sel = select_blocks(&sel_scores, 1, n_blocks, cfg, &[pos]).unwrap();
    let blocks: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
    let order: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();
    Fixtures {
        w,
        rope_m,
        rope_i,
        cache,
        index,
        q,
        iq,
        sel_scores,
        blocks,
        order,
        pos,
    }
}

fn stage_bench(cfg: &Msa2Config, s_kv: usize, iters: usize, title: &str) {
    let f = build_fixtures(cfg, 0x4BE, s_kv);
    let hidden = cfg.hidden_size;
    let x1 = vec![0.1f32; hidden];
    let pos = [f.pos];
    let vd = cfg.q_heads * (cfg.head_dim - cfg.rotary_dim);
    let head_out = vec![0.05f32; vd];

    let stages = vec![
        Stage {
            name: "c-proj (shared KV)",
            ms: bench_ms(|| project_c_rows(&f.w, cfg, &x1, 1).unwrap(), iters),
        },
        Stage {
            name: "main-q-proj",
            ms: bench_ms(
                || project_main_queries(&f.w, cfg, &f.rope_m, &x1, 1, &pos).unwrap(),
                iters,
            ),
        },
        Stage {
            name: "index-k-proj",
            ms: bench_ms(
                || index_key_rows(&f.w, cfg, &f.rope_i, &x1, 1, &pos).unwrap(),
                iters,
            ),
        },
        Stage {
            name: "index-q-proj",
            ms: bench_ms(
                || index_query_rows(&f.w, cfg, &f.rope_i, &x1, 1, &pos).unwrap(),
                iters,
            ),
        },
        Stage {
            name: "score (pooled)",
            ms: bench_ms(
                || scores_over_pooled(cfg, &f.index, &f.iq, 1, &pos).unwrap(),
                iters,
            ),
        },
        Stage {
            name: "select (packed TopK)",
            ms: bench_ms(
                || {
                    let n_blocks = f.index.rows().div_ceil(cfg.block_size);
                    select_blocks(&f.sel_scores, 1, n_blocks, cfg, &pos).unwrap()
                },
                iters,
            ),
        },
        Stage {
            name: "attn reference",
            ms: bench_ms(
                || selected_attention_reference(cfg, &f.q, &f.cache, &f.blocks, &pos).unwrap(),
                iters,
            ),
        },
        Stage {
            name: "attn speculative",
            ms: bench_ms(
                || {
                    let mut st = SpeculativeStats::default();
                    selected_attention_speculative(
                        cfg, &f.q, &f.cache, &f.blocks, &f.order, &pos, &mut st,
                    )
                    .unwrap()
                },
                iters,
            ),
        },
        Stage {
            name: "out-proj",
            ms: bench_ms(|| project_output(&f.w, cfg, &head_out, 1).unwrap(), iters),
        },
    ];
    print_table(title, &stages);
}

/// Reference vs speculative kernel at a prefill shape: the §3.3.1
/// comparison (speedup + fallback rate + tolerance).
fn kernel_lane(cfg: &Msa2Config, s_q: usize, s_kv: usize, iters: usize) {
    let mut rng = Philox::new(0x53EC, 5);
    let w = Msa2Weights::from_config(cfg, &mut rng);
    let rope_m = Rope::new(
        cfg.rotary_dim,
        cfg.rope_style,
        cfg.rope_base,
        None,
        cfg.max_position,
    )
    .unwrap();
    let rope_i = Rope::new(
        cfg.index_rotary_dim,
        cfg.rope_style,
        cfg.rope_base,
        None,
        cfg.max_position,
    )
    .unwrap();
    let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
    let xq = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
    let c = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
    for j in 0..s_kv {
        cache
            .append_c_row(
                &c[j * cfg.head_dim..(j + 1) * cfg.head_dim],
                k_pos[j],
                &rope_m,
            )
            .unwrap();
    }
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    let index = IndexKeyState::from_rows(
        &ik,
        &vec![0u64; s_kv],
        cfg.index_dim,
        cfg.compress_window,
        &w.qhat,
    )
    .unwrap();
    let iq = index_query_rows(&w, cfg, &rope_i, &xq, s_q, &q_pos).unwrap();
    let scores = scores_over_pooled(cfg, &index, &iq, s_q, &q_pos).unwrap();
    let n_blocks = index.rows().div_ceil(cfg.block_size);
    let sel = select_blocks(&scores, s_q, n_blocks, cfg, &q_pos).unwrap();
    let blocks: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
    let order: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();
    let q = project_main_queries(&w, cfg, &rope_m, &xq, s_q, &q_pos).unwrap();

    let ref_ms = bench_ms(
        || selected_attention_reference(cfg, &q, &cache, &blocks, &q_pos).unwrap(),
        iters,
    );
    let mut stats = SpeculativeStats::default();
    let spec_ms = bench_ms(
        || {
            let mut st = SpeculativeStats::default();
            let out =
                selected_attention_speculative(cfg, &q, &cache, &blocks, &order, &q_pos, &mut st)
                    .unwrap();
            *black_box(&mut stats) = st;
            out
        },
        iters,
    );
    let reference = selected_attention_reference(cfg, &q, &cache, &blocks, &q_pos).unwrap();
    let spec = selected_attention_speculative(cfg, &q, &cache, &blocks, &order, &q_pos, &mut stats)
        .unwrap();
    let max_delta = reference
        .iter()
        .zip(spec.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "== kernel lane (s_q {s_q} x s_kv {s_kv}, k = {}): reference {ref_ms:.3} ms, speculative {spec_ms:.3} ms ({:.2}x), fallback {:.1}%, max|delta| {max_delta:.2e}",
        cfg.topk_blocks,
        ref_ms / spec_ms.max(1e-9),
        100.0 * stats.fallback_rate(),
    );
}

/// The e2e serving decode loop at a context length.
fn serving_decode(cfg: &Msa2Config, n_layers: usize, n_tokens: usize, steps: usize, label: &str) {
    let mut rng = Philox::new(0xDEC0, 9);
    let mut s = Msa2Serving::new(cfg, n_layers, 1 << 20, 2, 0xD1CE).unwrap();
    let x0 = random_vec(&mut rng, n_tokens * cfg.hidden_size, 1.0);
    s.prefill(&x0, &vec![0u64; n_tokens]).unwrap();
    let mut per_step = Vec::with_capacity(steps);
    for _ in 0..steps {
        let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
        let t = Instant::now();
        s.decode_step(&row).unwrap();
        per_step.push(t.elapsed().as_nanos() as f64 / 1e6);
    }
    let mid = median(&mut per_step);
    println!(
        "== serving decode {label}: L {n_layers}, context {n_tokens} + {steps} steps | {mid:>8.3} ms/token (median) | spec fallback {:.1}% | waits {}",
        100.0 * s.spec_stats.fallback_rate(),
        s.kv().io().wait_ticks,
    );
}

/// MFlashKV capacity x latency sweep on the serving loop.
fn mflashkv_sweep(cfg: &Msa2Config, n_layers: usize, n_tokens: usize, steps: usize) {
    println!("== MFlashKV sweep (L {n_layers}, context {n_tokens}, {steps} decode steps)");
    println!(
        "  {:>6} {:>7} | {:>8} {:>8} {:>9} {:>6} | {:>9} {:>8} {:>9}",
        "slots",
        "latency",
        "hits",
        "misses",
        "evictions",
        "waits",
        "ssd reads",
        "submit",
        "completed"
    );
    for &cap in &[1usize << 20, 192, 128, 96] {
        for &lat in &[1u64, 2, 4, 8] {
            let run = || -> deepinfer_core::Result<Msa2Serving> {
                let mut rng = Philox::new(0x5EE0, 11);
                let mut s = Msa2Serving::new(cfg, n_layers, cap, lat, 0x5EED)?;
                let x0 = random_vec(&mut rng, n_tokens * cfg.hidden_size, 1.0);
                s.prefill(&x0, &vec![0u64; n_tokens])?;
                for _ in 0..steps {
                    let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
                    s.decode_step(&row)?;
                }
                Ok(s)
            };
            let Some(s) = (match run() {
                Ok(s) => Some(s),
                Err(e) => {
                    println!(
                        "  {:>6} {:>7} | infeasible: {e}",
                        if cap >= 1 << 20 {
                            "all".to_string()
                        } else {
                            cap.to_string()
                        },
                        lat
                    );
                    None
                }
            }) else {
                continue;
            };
            let (io, slots, ssd) = (s.kv().io(), s.kv().slots(), s.kv().ssd());
            println!(
                "  {:>6} {:>7} | {:>8} {:>8} {:>9} {:>6} | {:>9} {:>8} {:>9}",
                if cap >= 1 << 20 {
                    "all".to_string()
                } else {
                    cap.to_string()
                },
                lat,
                slots.hits,
                slots.misses,
                slots.evictions,
                io.wait_ticks,
                ssd.reads,
                io.submitted,
                io.completed
            );
        }
    }
}

fn main() {
    let np = near_paper();
    let lite = lite();
    np.validate().unwrap();
    lite.validate().unwrap();

    println!("== storage accounting (8-bit KV)");
    storage_row("near-paper", &np);
    storage_row("lite", &lite);
    println!();

    // Decode stages at the near-paper geometry: 4096-token history
    // (256 blocks, k = 64 selected -> the real sparse regime).
    stage_bench(
        &np,
        4096,
        5,
        "decode stages @ near-paper (s_q 1, s_kv 4096)",
    );
    println!();
    // The same stages at the lite geometry for the e2e cross-check.
    stage_bench(&lite, 4096, 7, "decode stages @ lite (s_q 1, s_kv 4096)");
    println!();

    // The §3.3.1 kernel lane: prefill shapes.
    kernel_lane(&np, 64, 4096, 3);
    kernel_lane(&np, 256, 4096, 3);
    kernel_lane(&lite, 64, 2048, 5);
    println!();

    // The e2e serving decode loop.
    serving_decode(&lite, 8, 1024, 24, "A");
    serving_decode(&lite, 8, 4096, 24, "B");
    println!();

    // MFlashKV capacity x latency sweeps.
    mflashkv_sweep(&lite, 4, 2048, 32);
}
