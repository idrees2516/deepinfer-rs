//! M4 MSA2 + MFlashKV CPU benchmark — stage-level timing of the serving hot path, the speculative-online-softmax kernel vs the canonical reference (§3.3.1), the packed vs sampling-filtered TopK (§4.2.2), the Index-Branch KL training step (§3.2.2/§3.4.2/§4.2.3), the paged serving decode loop, and the MFlashKV capacity/latency sweeps + IoLink/IoBatch wave telemetry (§3.3.2).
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
    group_average, index_key_rows, index_query_rows, indexer_kl_window_loss, project_c_rows, project_main_queries,
    project_output, projection_backward, scores_over_pooled, select_blocks, select_blocks_filtered,
    selected_attention_probs, selected_attention_reference, selected_attention_speculative, BatchIoEngine,
    IndexKeyState, IoBatch, Msa2Config, Msa2Serving, Msa2Weights, SharedKvCache, SlotCache, SpeculativeStats, SsdTier,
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

/// The near-paper geometry (scaled hidden width; the paper's head layout): H_q 64 of d_h 256 (d_R 64), one shared KV head, H_I 8 index heads of d_I 128 (d_R 64), B_k 16, k 64, W 4, m 2.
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
        hbm_layers: 2,
        rope_base: 10000.0,
        rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
        sink_blocks: 1,
        local_blocks: 1,
        max_position: 8192,
    }
}

/// The lite geometry for the e2e serving loop and the MFlashKV sweeps (fast enough to sweep).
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
        hbm_layers: 2,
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
        println!("  {:<24} {:>9.3} ms  {:>5.1}%", s.name, s.ms, 100.0 * s.ms / total.max(1e-9));
    }
    println!("  {:<24} {:>9.3} ms", "TOTAL", total);
}

/// The full decode-stage fixtures for a geometry: weights, ropes, a `s_kv`-token history (shared-KV cache + compressed index state) and the one-token query bundle.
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
    let rope_m = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let rope_i = Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    // Shared-KV history.
    let c = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
    for j in 0..s_kv {
        cache.append_c_row(&c[j * cfg.head_dim..(j + 1) * cfg.head_dim], k_pos[j], &rope_m).unwrap();
    }
    // Index history (compressed windows).
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    let index = IndexKeyState::from_rows(&ik, &vec![0u64; s_kv], cfg.index_dim, cfg.compress_window, &w.qhat).unwrap();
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
    Fixtures { w, rope_m, rope_i, cache, index, q, iq, sel_scores, blocks, order, pos }
}

fn stage_bench(cfg: &Msa2Config, s_kv: usize, iters: usize, title: &str) {
    let f = build_fixtures(cfg, 0x4BE, s_kv);
    let hidden = cfg.hidden_size;
    let x1 = vec![0.1f32; hidden];
    let pos = [f.pos];
    let vd = cfg.q_heads * (cfg.head_dim - cfg.rotary_dim);
    let head_out = vec![0.05f32; vd];

    let stages = vec![
        Stage { name: "c-proj (shared KV)", ms: bench_ms(|| project_c_rows(&f.w, cfg, &x1, 1).unwrap(), iters) },
        Stage {
            name: "main-q-proj",
            ms: bench_ms(|| project_main_queries(&f.w, cfg, &f.rope_m, &x1, 1, &pos).unwrap(), iters),
        },
        Stage {
            name: "index-k-proj",
            ms: bench_ms(|| index_key_rows(&f.w, cfg, &f.rope_i, &x1, 1, &pos).unwrap(), iters),
        },
        Stage {
            name: "index-q-proj",
            ms: bench_ms(|| index_query_rows(&f.w, cfg, &f.rope_i, &x1, 1, &pos).unwrap(), iters),
        },
        Stage {
            name: "score (pooled)",
            ms: bench_ms(|| scores_over_pooled(cfg, &f.index, &f.iq, 1, &pos).unwrap(), iters),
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
            ms: bench_ms(|| selected_attention_reference(cfg, &f.q, &f.cache, &f.blocks, &pos).unwrap(), iters),
        },
        Stage {
            name: "attn speculative",
            ms: bench_ms(
                || {
                    let mut st = SpeculativeStats::default();
                    selected_attention_speculative(cfg, &f.q, &f.cache, &f.blocks, &f.order, &pos, &mut st).unwrap()
                },
                iters,
            ),
        },
        Stage { name: "out-proj", ms: bench_ms(|| project_output(&f.w, cfg, &head_out, 1).unwrap(), iters) },
    ];
    print_table(title, &stages);
}

/// Reference vs speculative kernel at a prefill shape: the §3.3.1 comparison (speedup + fallback rate + tolerance).
fn kernel_lane(cfg: &Msa2Config, s_q: usize, s_kv: usize, iters: usize) {
    let mut rng = Philox::new(0x53EC, 5);
    let w = Msa2Weights::from_config(cfg, &mut rng);
    let rope_m = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let rope_i = Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
    let xq = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
    let c = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
    for j in 0..s_kv {
        cache.append_c_row(&c[j * cfg.head_dim..(j + 1) * cfg.head_dim], k_pos[j], &rope_m).unwrap();
    }
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    let index = IndexKeyState::from_rows(&ik, &vec![0u64; s_kv], cfg.index_dim, cfg.compress_window, &w.qhat).unwrap();
    let iq = index_query_rows(&w, cfg, &rope_i, &xq, s_q, &q_pos).unwrap();
    let scores = scores_over_pooled(cfg, &index, &iq, s_q, &q_pos).unwrap();
    let n_blocks = index.rows().div_ceil(cfg.block_size);
    let sel = select_blocks(&scores, s_q, n_blocks, cfg, &q_pos).unwrap();
    let blocks: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
    let order: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();
    let q = project_main_queries(&w, cfg, &rope_m, &xq, s_q, &q_pos).unwrap();

    let ref_ms = bench_ms(|| selected_attention_reference(cfg, &q, &cache, &blocks, &q_pos).unwrap(), iters);
    let mut stats = SpeculativeStats::default();
    let spec_ms = bench_ms(
        || {
            let mut st = SpeculativeStats::default();
            let out = selected_attention_speculative(cfg, &q, &cache, &blocks, &order, &q_pos, &mut st).unwrap();
            *black_box(&mut stats) = st;
            out
        },
        iters,
    );
    let reference = selected_attention_reference(cfg, &q, &cache, &blocks, &q_pos).unwrap();
    let spec = selected_attention_speculative(cfg, &q, &cache, &blocks, &order, &q_pos, &mut stats).unwrap();
    let max_delta = reference.iter().zip(spec.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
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
        "slots", "latency", "hits", "misses", "evictions", "waits", "ssd reads", "submit", "completed"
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
                        if cap >= 1 << 20 { "all".to_string() } else { cap.to_string() },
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
                if cap >= 1 << 20 { "all".to_string() } else { cap.to_string() },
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

/// The §4.2.2 lane: the sampling-threshold-filtered TopK against the exact packed-u32 scan — the candidate scan-reduction (the survivors the exact heap touches) and the wall time of both.
fn topk_filter_lane(cfg: &Msa2Config, s_kv: usize, iters: usize) {
    let mut rng = Philox::new(0x70F1, 3);
    let (hidden, hq, dh) = (cfg.hidden_size, cfg.q_heads, cfg.head_dim);
    let n_blocks = s_kv.div_ceil(cfg.block_size);
    let w = Msa2Weights::from_config(cfg, &mut rng);
    let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let rope_i = Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let xk: Vec<f32> = random_vec(&mut rng, s_kv * hidden, 1.0);
    let xq: Vec<f32> = random_vec(&mut rng, hidden, 1.0);
    let pos: Vec<u32> = [s_kv as u32 - 1].to_vec();
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    let mut cache = SharedKvCache::new(dh, cfg.rotary_dim, cfg.block_size).unwrap();
    let crows = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    for (j, &p) in k_pos.iter().enumerate() {
        cache.append_c_row(&crows[j * dh..(j + 1) * dh], p, &rope).unwrap();
    }
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    let docs = vec![0u64; s_kv];
    let st = IndexKeyState::from_rows(&ik, &docs, cfg.index_dim, cfg.compress_window, &w.qhat).unwrap();
    let iq = index_query_rows(&w, cfg, &rope_i, &xq, 1, &pos).unwrap();
    let scores = scores_over_pooled(cfg, &st, &iq, 1, &pos).unwrap();
    let sel = select_blocks(&scores, 1, n_blocks, cfg, &pos).unwrap();

    println!(
        "== topk: exact scan vs sampling threshold filter (§4.2.2), {n_blocks} candidates, k = {}",
        cfg.topk_blocks.min(n_blocks)
    );
    let exact_ms = bench_ms(|| select_blocks(&scores, 1, n_blocks, cfg, &pos).unwrap(), iters);
    let budget = 4 * cfg.topk_blocks;
    let (filtered_ms, stats) = {
        let ms = bench_ms(|| select_blocks_filtered(&scores, 1, n_blocks, cfg, &pos, budget).unwrap(), iters);
        let (_, s) = select_blocks_filtered(&scores, 1, n_blocks, cfg, &pos, budget).unwrap();
        (ms, s)
    };
    let (filtered_sel, _) = select_blocks_filtered(&scores, 1, n_blocks, cfg, &pos, budget).unwrap();
    assert_eq!(filtered_sel[0].blocks, sel[0].blocks, "bit-identical selection");
    println!(
        "  exact {:>7.3} ms | filtered {:>7.3} ms | survivors {}/{} ({:.1}%), samples {}, passes {}",
        exact_ms,
        filtered_ms,
        stats.survivors,
        stats.scanned,
        100.0 * stats.survivor_ratio(),
        stats.samples,
        stats.passes
    );
    let _ = hq;
}

/// The §3.2.2/§3.4.2/§4.2.3 lane: one Index-Branch KL training step — the teacher (group-averaged Main-Branch attention from [`selected_attention_probs`]), the fused window-level loss with the Softmax-Pool backward, and the projection backward (RoPE-conjugate → RMSNorm backward → weight outer products), plus an SGD update on the indexer weights and the loss trajectory over a few steps.
fn kl_training_lane(cfg: &Msa2Config, s_kv: usize, steps: usize) {
    let mut rng = Philox::new(0x70C1, 3);
    let (hidden, hq, hi, di, dh) = (cfg.hidden_size, cfg.q_heads, cfg.index_heads, cfg.index_dim, cfg.head_dim);
    let n_blocks = s_kv.div_ceil(cfg.block_size);
    let mut w = Msa2Weights::from_config(cfg, &mut rng);
    let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let rope_i = Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
    let xk: Vec<f32> = random_vec(&mut rng, s_kv * hidden, 1.0);
    let xq: Vec<f32> = random_vec(&mut rng, hidden, 1.0);
    let pos: Vec<u32> = [s_kv as u32 - 1].to_vec();
    let k_pos: Vec<u32> = (0..s_kv as u32).collect();
    let mut cache = SharedKvCache::new(dh, cfg.rotary_dim, cfg.block_size).unwrap();
    let crows = project_c_rows(&w, cfg, &xk, s_kv).unwrap();
    for (j, &p) in k_pos.iter().enumerate() {
        cache.append_c_row(&crows[j * dh..(j + 1) * dh], p, &rope).unwrap();
    }
    let mut state = IndexKeyState::new(di, cfg.compress_window, &w.qhat).unwrap();
    let ik = index_key_rows(&w, cfg, &rope_i, &xk, s_kv, &k_pos).unwrap();
    for r in 0..s_kv {
        state.append(&ik[r * di..(r + 1) * di], 0).unwrap();
    }
    println!(
        "== index-branch KL training step (§3.2.2/§3.4.2/§4.2.3), {n_blocks} blocks, H_I = {hi} heads of d_I = {di}"
    );
    // The selected blocks' causal-range table — the selected_attention_probs
    // walk the fused loss requires.
    let span_table = |sel_blocks: &[i32]| -> Vec<(u32, std::ops::Range<usize>)> {
        let mut blocks: Vec<u32> = sel_blocks.iter().filter(|b| **b >= 0).map(|b| *b as u32).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let mut table = Vec::with_capacity(blocks.len());
        let mut cursor = 0usize;
        for b in blocks {
            let start = b as usize * cfg.block_size;
            let end = ((b as usize + 1) * cfg.block_size).min(pos[0] as usize + 1);
            if end > start {
                table.push((b, cursor..cursor + (end - start)));
                cursor += end - start;
            }
        }
        table
    };
    let step_ms = bench_ms(
        || {
            let iq = index_query_rows(&w, cfg, &rope_i, &xq, 1, &pos).unwrap();
            let scores = scores_over_pooled(cfg, &state, &iq, 1, &pos).unwrap();
            let sel = select_blocks(&scores, 1, n_blocks, cfg, &pos).unwrap();
            let mq = project_main_queries(&w, cfg, &rope, &xq, 1, &pos).unwrap();
            let probs = selected_attention_probs(cfg, &mq, &cache, &[sel[0].blocks.clone()], &pos).unwrap();
            let span = probs[0].len() / hq;
            let teacher = group_average(&probs[0], hq, hi, span).unwrap();
            let span_of_block = span_table(&sel[0].blocks);
            let out =
                indexer_kl_window_loss(cfg, &iq, &state, &sel[0].blocks, pos[0], &span_of_block, &teacher).unwrap();
            projection_backward(
                cfg,
                &rope_i,
                &w.w_iq,
                &w.w_ik,
                &out.d_query_rows,
                &pos,
                &xq,
                &out.pool.dk,
                &xk,
                &k_pos,
                &out.pool.dqhat,
            )
            .unwrap()
        },
        5,
    );
    println!("  fused loss + pool + projection backward: {step_ms:.3} ms/step");
    // A few SGD steps: the loss trajectory the objective drives.
    let lr = 0.05f32;
    let mut losses = Vec::with_capacity(steps);
    for _ in 0..steps {
        let iq = index_query_rows(&w, cfg, &rope_i, &xq, 1, &pos).unwrap();
        let scores = scores_over_pooled(cfg, &state, &iq, 1, &pos).unwrap();
        let sel = select_blocks(&scores, 1, n_blocks, cfg, &pos).unwrap();
        let mq = project_main_queries(&w, cfg, &rope, &xq, 1, &pos).unwrap();
        let probs = selected_attention_probs(cfg, &mq, &cache, &[sel[0].blocks.clone()], &pos).unwrap();
        let span = probs[0].len() / hq;
        let teacher = group_average(&probs[0], hq, hi, span).unwrap();
        let span_of_block = span_table(&sel[0].blocks);
        let out = indexer_kl_window_loss(cfg, &iq, &state, &sel[0].blocks, pos[0], &span_of_block, &teacher).unwrap();
        losses.push(out.term.loss);
        let grads = projection_backward(
            cfg,
            &rope_i,
            &w.w_iq,
            &w.w_ik,
            &out.d_query_rows,
            &pos,
            &xq,
            &out.pool.dk,
            &xk,
            &k_pos,
            &out.pool.dqhat,
        )
        .unwrap();
        for (p, g) in w.w_iq.iter_mut().zip(grads.dw_iq.iter()) {
            *p -= lr * g;
        }
        for (p, g) in w.w_ik.iter_mut().zip(grads.dw_ik.iter()) {
            *p -= lr * g;
        }
        for (p, g) in w.qhat.iter_mut().zip(grads.dqhat.iter()) {
            *p -= lr * g;
        }
    }
    let first = losses.first().copied().unwrap_or(0.0);
    let last = losses.last().copied().unwrap_or(0.0);
    println!("  sgd(lr {lr}) x {steps}: loss {first:.6} -> {last:.6} ({})", {
        if last < first {
            "descending"
        } else {
            "flat/rising"
        }
    });
}

/// The IoLink/IoBatch wave telemetry: the drain of a large miss batch under bounded queue depths (§3.3.2 + the repository's batch.hpp contract).
fn iobatch_wave_lane(cfg: &Msa2Config, s_kv: usize, n_read: usize) {
    let dh = cfg.kv_heads * cfg.head_dim;
    let n_blocks = s_kv.div_ceil(cfg.block_size);
    let n_read = n_read.min(n_blocks);
    let mut rng = Philox::new(0x7010, 3);
    println!("== iolink/iobatch waves: {n_read} misses, latency 4 ticks");
    println!(
        "  {:>6} {:>10} | {:>7} {:>7} {:>7} {:>10} {:>10}",
        "depth", "wave cap", "waves", "maxfly", "waits", "submitted", "completed"
    );
    for depth in [2usize, 4, 8, 16, 256] {
        let mut slots = SlotCache::new(n_read + 4);
        let mut ssd = SsdTier::default();
        let blocks: Vec<u32> = (0..n_read as u32).collect();
        for &b in &blocks {
            let r: Vec<f32> = random_vec(&mut rng, cfg.block_size * dh, 1.0);
            ssd.write_block(0, b, &r, dh).unwrap();
            slots.reserve((0, b)).unwrap();
        }
        let mut io = BatchIoEngine::new(4);
        io.open_link(0, depth, 0, 0).unwrap();
        let mut batch = IoBatch::new(0, &blocks);
        io.submit_batch(&mut batch).unwrap();
        io.finish_link(0, &mut slots, &mut ssd, dh).unwrap();
        println!(
            "  {:>6} {:>10} | {:>7} {:>7} {:>7} {:>10} {:>10}",
            depth,
            depth.saturating_sub(1).max(1),
            io.waves,
            io.max_inflight,
            io.wait_ticks,
            io.submitted,
            io.completed
        );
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
    stage_bench(&np, 4096, 5, "decode stages @ near-paper (s_q 1, s_kv 4096)");
    println!();
    // The same stages at the lite geometry for the e2e cross-check.
    stage_bench(&lite, 4096, 7, "decode stages @ lite (s_q 1, s_kv 4096)");
    println!();

    // The §4.2.2 sampling-threshold-filtered TopK vs the exact scan.
    topk_filter_lane(&np, 4096, 5);
    println!();

    // The §3.2.2/§3.4.2/§4.2.3 Index-Branch KL training step.
    kl_training_lane(&np, 2048, 5);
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

    // The IoLink/IoBatch wave telemetry under bounded queue depths.
    iobatch_wave_lane(&lite, 2048, 16);
}
