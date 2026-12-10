//! The qwen4 runner: load a GGUF (any shard of a split set, with the
//! optional `--ple` engram table swap) and generate text — Qwen4-35B-A3B
//! running out-of-core through the MFlashKV-style weight tier.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example qwen4_run --release -- \
//!   --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
//!   [--ple /path/to/engram-Q8_0.gguf_file] [--prompt "..."] [--max 64]
//!   [--budget-mb 1400] [--expert-cache-mb 384] [--row-cache-mb 48]
//!   [--ctx 4096] [--temp 0] [--top-p 0.95] [--draft 3] [--no-spec]
//! ```

use std::time::Instant;

use deepinfer_core::Result;
use deepinfer_qwen4::engine::{GenerateOptions, LoadOptions, Qwen4Engine};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model = String::new();
    let mut ple = None;
    let mut lamq = None;
    let mut prompt = "Give three tips for staying productive while working from home.".to_string();
    let mut max = 64usize;
    let mut budget_mb = 1000usize;
    let mut expert_cache_mb = 700usize;
    let mut row_cache_mb = 32usize;
    let mut ctx = 4096usize;
    let mut temp = 0.0f32;
    let mut top_p = 1.0f32;
    let mut chat = true;
    // Speculation defaults on with the adaptive controller: it probes
    // depth 0 (plain greedy) alongside the draft depths and keeps
    // whichever measured best, so a box where the verify batch's expert
    // union does not pay self-disables drafting.
    let mut spec = true;
    let mut draft = 3usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next().unwrap_or_default(),
            "--lamq" => lamq = args.next(),
            "--ple" => ple = args.next(),
            "--prompt" | "-p" => prompt = args.next().unwrap_or_default(),
            "--max" => max = args.next().and_then(|v| v.parse().ok()).unwrap_or(max),
            "--budget-mb" => budget_mb = args.next().and_then(|v| v.parse().ok()).unwrap_or(budget_mb),
            "--expert-cache-mb" => {
                expert_cache_mb = args.next().and_then(|v| v.parse().ok()).unwrap_or(expert_cache_mb)
            }
            "--row-cache-mb" => row_cache_mb = args.next().and_then(|v| v.parse().ok()).unwrap_or(row_cache_mb),
            "--ctx" => ctx = args.next().and_then(|v| v.parse().ok()).unwrap_or(ctx),
            "--temp" => temp = args.next().and_then(|v| v.parse().ok()).unwrap_or(temp),
            "--top-p" => top_p = args.next().and_then(|v| v.parse().ok()).unwrap_or(top_p),
            "--draft" => draft = args.next().and_then(|v| v.parse().ok()).unwrap_or(draft),
            "--raw" => chat = false,
            "--no-spec" => spec = false,
            "--spec" => spec = true,
            _ => {}
        }
    }
    if model.is_empty() {
        eprintln!(
            "usage: qwen4_run --model <gguf> [--ple <table>] [--prompt <text>] [--max N]\
             [--budget-mb N] [--expert-cache-mb N] [--row-cache-mb N] [--ctx N]\
             [--draft N] [--no-spec] [--temp T] [--top-p P] [--raw]"
        );
        std::process::exit(2);
    }
    let opts = LoadOptions {
        lamq: lamq.map(std::path::PathBuf::from),
        ple_table: ple.map(std::path::PathBuf::from),
        cache_budget: budget_mb * 1024 * 1024,
        expert_cache: expert_cache_mb * 1024 * 1024,
        row_cache: row_cache_mb * 1024 * 1024,
        context: ctx,
        pin_head: true,
        mtp: spec,
        draft,
    };
    let t0 = Instant::now();
    println!(
        "loading {model} (pages {budget_mb} MiB, experts {expert_cache_mb} MiB, rows {row_cache_mb} MiB, ctx {ctx}, draft {draft}) ..."
    );
    // Auto-detect the MTP head: a file without it disables speculation.
    let mut engine = match Qwen4Engine::load(&model, &opts) {
        Ok(e) => e,
        Err(_) if opts.mtp => {
            let mut no_mtp = opts.clone();
            no_mtp.mtp = false;
            let engine = Qwen4Engine::load(&model, &no_mtp)?;
            eprintln!("note: no MTP head in this file; running without speculation");
            engine
        }
        Err(e) => return Err(e),
    };
    let has_mtp = engine.mtp.is_some();
    println!(
        "loaded in {:.1}s: {} layers ({} GDN + {} QSA), hc {}, {} experts ({} active), vocab {}, PLE {}, MTP {}",
        t0.elapsed().as_secs_f32(),
        engine.cfg.n_layer,
        engine.cfg.gdn_layers().len(),
        engine.cfg.qsa_layers().len(),
        engine.cfg.hc,
        engine.cfg.n_expert,
        engine.cfg.n_expert_used,
        engine.cfg.vocab,
        engine.cfg.ple.is_some(),
        has_mtp,
    );

    let prompt_ids = if chat { engine.chat_prompt_ids(&prompt) } else { engine.tok.encode(&prompt)? };
    println!("prompt: {} tokens", prompt_ids.len());

    let gen = GenerateOptions { max_tokens: max, temperature: temp, top_p, ..Default::default() };
    let t1 = Instant::now();
    let mut n_new = 0usize;
    let mut full = String::new();
    let tier_probe = engine.model.tier.clone();
    engine.generate(&prompt_ids, &gen, |_, text| {
        n_new += 1;
        full.push_str(text);
        print!("{text}");
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        if n_new % 4 == 0 {
            let s = tier_probe.stats();
            let rss = std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|t| {
                    t.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .map(|l| l.split_whitespace().nth(1).unwrap_or("?").to_string())
                })
                .unwrap_or_else(|| "?".into());
            eprintln!(
                " [tok {n_new}: rss {rss}kB, pages {} MiB ({}), experts {} MiB ({}/{}), rows {} MiB ({}/{})]",
                s.cached / (1024 * 1024),
                s.pages,
                s.expert_cached / (1024 * 1024),
                s.expert_hits,
                s.expert_misses,
                s.row_cached / (1024 * 1024),
                s.row_hits,
                s.row_misses,
            );
        }
        Ok(true)
    })?;
    println!();
    let dt = t1.elapsed().as_secs_f32();
    let stats = engine.tier_stats();
    println!(
        "\n[{n_new} tokens in {dt:.1}s = {:.3} tok/s | tier: {} hits / {} misses, {} MiB read, {} MiB pages, {} MiB pinned | experts: {} hits / {} misses, {} MiB slabs | rows: {} hits / {} misses]",
        n_new as f32 / dt.max(1e-9),
        stats.hits,
        stats.misses,
        stats.bytes_read / (1024 * 1024),
        stats.cached / (1024 * 1024),
        stats.pinned / (1024 * 1024),
        stats.expert_hits,
        stats.expert_misses,
        stats.expert_cached / (1024 * 1024),
        stats.row_hits,
        stats.row_misses,
    );
    if has_mtp {
        let s = engine.spec;
        println!(
            "[spec: {} rounds, {} drafted / {} accepted = {:.2} accepted/round, mean {:.2} tokens/round, {} rollbacks | depths (plain,1,2,3,4): {:?}]",
            s.rounds,
            s.drafted,
            s.accepted,
            if s.drafted > 0 { s.accepted as f32 / s.drafted as f32 } else { 0.0 },
            s.mean_len(),
            s.rollbacks,
            s.depth_rounds,
        );
    }
    Ok(())
}
