//! The qwen4 runner: load a GGUF (any shard of a split set, with the
//! optional `--ple` engram table swap) and generate text — Qwen4-35B-A3B
//! running out-of-core through the MFlashKV-style weight tier.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example qwen4_run --release -- \
//!   --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
//!   [--ple /path/to/engram-Q8_0.gguf_file] [--prompt "..."] [--max 64]
//!   [--budget-mb 1536] [--ctx 4096] [--temp 0] [--top-p 0.95]
//! ```

use std::time::Instant;

use deepinfer_core::Result;
use deepinfer_qwen4::engine::{GenerateOptions, LoadOptions, Qwen4Engine};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model = String::new();
    let mut ple = None;
    let mut prompt = "Give three tips for staying productive while working from home.".to_string();
    let mut max = 64usize;
    let mut budget_mb = 1536usize;
    let mut ctx = 4096usize;
    let mut temp = 0.0f32;
    let mut top_p = 1.0f32;
    let mut chat = true;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next().unwrap_or_default(),
            "--ple" => ple = args.next(),
            "--prompt" | "-p" => prompt = args.next().unwrap_or_default(),
            "--max" => max = args.next().and_then(|v| v.parse().ok()).unwrap_or(max),
            "--budget-mb" => budget_mb = args.next().and_then(|v| v.parse().ok()).unwrap_or(budget_mb),
            "--ctx" => ctx = args.next().and_then(|v| v.parse().ok()).unwrap_or(ctx),
            "--temp" => temp = args.next().and_then(|v| v.parse().ok()).unwrap_or(temp),
            "--top-p" => top_p = args.next().and_then(|v| v.parse().ok()).unwrap_or(top_p),
            "--raw" => chat = false,
            _ => {}
        }
    }
    if model.is_empty() {
        eprintln!("usage: qwen4_run --model <gguf> [--ple <table>] [--prompt <text>] [--max N]");
        std::process::exit(2);
    }
    let opts = LoadOptions {
        ple_table: ple.map(std::path::PathBuf::from),
        cache_budget: budget_mb * 1024 * 1024,
        context: ctx,
        pin_head: true,
    };
    let t0 = Instant::now();
    println!("loading {model} (budget {budget_mb} MiB, ctx {ctx}) ...");
    let mut engine = Qwen4Engine::load(&model, &opts)?;
    println!(
        "loaded in {:.1}s: {} layers ({} GDN + {} QSA), hc {}, {} experts ({} active), vocab {}, PLE {}",
        t0.elapsed().as_secs_f32(),
        engine.cfg.n_layer,
        engine.cfg.gdn_layers().len(),
        engine.cfg.qsa_layers().len(),
        engine.cfg.hc,
        engine.cfg.n_expert,
        engine.cfg.n_expert_used,
        engine.cfg.vocab,
        engine.cfg.ple.is_some(),
    );

    let prompt_ids = if chat { engine.chat_prompt_ids(&prompt) } else { engine.tok.encode(&prompt)? };
    println!("prompt: {} tokens", prompt_ids.len());

    let gen = GenerateOptions { max_tokens: max, temperature: temp, top_p, ..Default::default() };
    let t1 = Instant::now();
    let mut n_new = 0usize;
    let mut full = String::new();
    engine.generate(&prompt_ids, &gen, |_, text| {
        n_new += 1;
        full.push_str(text);
        print!("{text}");
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        Ok(true)
    })?;
    println!();
    let dt = t1.elapsed().as_secs_f32();
    let stats = engine.tier_stats();
    println!(
        "\n[{n_new} tokens in {dt:.1}s = {:.2} tok/s | tier: {} hits / {} misses, {} MiB read, {} MiB cached, {} MiB pinned]",
        n_new as f32 / dt.max(1e-9),
        stats.hits,
        stats.misses,
        stats.bytes_read / (1024 * 1024),
        stats.cached / (1024 * 1024),
        stats.pinned / (1024 * 1024),
    );
    Ok(())
}
