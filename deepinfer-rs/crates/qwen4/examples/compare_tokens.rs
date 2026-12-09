//! Token-level comparison harness against llama.cpp: loads a (synthetic)
//! GGUF and prints, per prompt, the greedy token ids and text — diff this
//! against the reference engine's raw `/completion` output.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example compare_tokens --release -- /tmp/tiny.gguf
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::engine::{GenerateOptions, LoadOptions, Qwen4Engine};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: compare_tokens <model.gguf>");
    let prompts = ["hello world", "the quick", "zebra 42", "abc def ghi jkl", "x"];
    let opts =
        LoadOptions { ple_table: None, cache_budget: 256 << 20, context: 512, pin_head: true, ..Default::default() };
    for p in prompts {
        let mut engine = Qwen4Engine::load(&path, &opts)?;
        let ids = engine.tok.encode(p)?;
        let gen = GenerateOptions { max_tokens: 6, temperature: 0.0, ..Default::default() };
        let mut out_ids = Vec::new();
        let mut text = String::new();
        engine.generate(&ids, &gen, |id, t| {
            out_ids.push(id);
            text.push_str(t);
            Ok(true)
        })?;
        {
            // The fingerprint: argmax + logprob of the first generated token.
            let mut e2 = Qwen4Engine::load(&path, &opts)?;
            let l = e2.prefill(&ids)?;
            let (bi, bv) =
                l.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| if *v > bv { (i, *v) } else { (bi, bv) });
            let mx: f32 = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = l.iter().map(|v| f64::from((v - mx).exp())).sum();
            let lp = bv - mx - sum.ln() as f32;
            println!("  fingerprint: id {bi} logprob {lp:.5}");
        }
        println!("prompt {p:?} | prompt_ids {ids:?} | gen_ids {out_ids:?} | text {text:?}");
    }
    Ok(())
}
