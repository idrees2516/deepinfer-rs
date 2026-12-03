//! Runtime decode benchmark — per-token decode cost vs context length.
//!
//! ```text
//! cargo run -p deepinfer-runtime --release --example decode_bench
//! ```
//!
//! Prefills a medium CPU-reference model (hidden 512, 2 self + 2 cross
//! layers, DSA indexer index-dim 512) at three context lengths and times
//! 64 greedy decode steps each. The incremental indexer-key path
//! (`project_k_rows_append` + `scores_ex_kproj`) makes the per-step
//! indexer cost independent of the cached history length; the number to
//! watch is the growth of `ms/token` with `context`.

use deepinfer_runtime::{DeepSeekModel, ModelConfig};
use std::time::Instant;

fn medium_cfg(context: usize) -> ModelConfig {
    let mut cfg = ModelConfig::v41_tiny();
    cfg.hidden_size = 512;
    cfg.vocab_size = 512;
    cfg.max_position_embeddings = context + 512;
    cfg.n_layers = 4;
    cfg.n_self_layers = 2;
    cfg.n_cross_layers = 2;
    cfg.layer_plan = deepinfer_dsa::LayerPlan::all_dsa(128, 2);
    cfg.swa_window = 256;
    cfg.q_lora_rank = 128;
    cfg.o_lora_rank = 128;
    cfg.o_groups = 1;
    cfg.dsa = deepinfer_dsa::LightningIndexerConfig {
        hidden_size: 512,
        num_heads: 8,
        head_dim: 64,
        block_size: 64,
        topk_tokens: 128,
        preselect_per_block: 8,
        quant_block: 2048,
        conv_kernels: vec![3, 7],
        extrapolation_window: None,
    };
    cfg.moe.hidden = 512;
    cfg.moe.intermediate = 128;
    cfg.mtp.hidden = 512;
    cfg.mtp.vocab = 512;
    cfg
}

fn run_case(context: usize, steps: usize) {
    let cfg = medium_cfg(context);
    let mut m = DeepSeekModel::random_init(&cfg, 7).unwrap();
    let prompt: Vec<u32> = (0..context).map(|i| (i * 31 % 500) as u32).collect();
    let t0 = Instant::now();
    let logits = m.prefill(0, &prompt).unwrap();
    let t_prefill = t0.elapsed();
    let mut tok = deepinfer_core::math::argmax(&logits).unwrap() as u32;
    // Warmup.
    for _ in 0..4 {
        let l = m.decode_step(0, tok).unwrap();
        tok = deepinfer_core::math::argmax(&l).unwrap() as u32;
    }
    let t0 = Instant::now();
    for _ in 0..steps {
        let l = m.decode_step(0, tok).unwrap();
        tok = deepinfer_core::math::argmax(&l).unwrap() as u32;
    }
    let t_decode = t0.elapsed();
    let us_per_tok = t_decode.as_secs_f64() * 1e6 / steps as f64;
    println!(
        "context {context:>5}: prefill {:>8.1} ms, decode {:>7.1} us/token ({} steps)",
        t_prefill.as_secs_f64() * 1e3,
        us_per_tok,
        steps
    );
}

fn main() {
    println!("runtime decode benchmark (2 self + 2 cross layers, idx 512)\n");
    // Profiling trace when PROF=1 is set (per-layer spans).
    if std::env::var("PROF").is_ok() {
        deepinfer_prof::init();
    }
    run_case(256, 64);
    run_case(1024, 64);
    run_case(2048, 64);
    if std::env::var("PROF").is_ok() {
        let report = deepinfer_prof::finish();
        std::fs::write(
            "decode_trace.json",
            deepinfer_prof::write_trace_json(&report),
        )
        .unwrap();
        println!("trace written to decode_trace.json");
    }
}
