//! GGUF inspector: dumps the metadata keys, the tensor directory summary
//! and the tokenizer shape of a model — the loader's ground-truth check.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example gguf_inspect --release -- <file.gguf>
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::config::config_from_gguf;
use deepinfer_qwen4::tokenizer::Qwen4Tokenizer;
use deepinfer_strata::gguf::GgufFile;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: gguf_inspect <file.gguf>");
    let g = GgufFile::open(&path)?;
    println!("file: {} ({} bytes, alignment {})", g.path.display(), g.file_len, g.alignment);
    println!("arch: {:?}", g.arch());
    println!("kv pairs: {}, tensors: {}, data starts at {}", g.kv.len(), g.tensors.len(), g.data_start);

    println!("\n== metadata ==");
    for (k, v) in &g.kv {
        let text = match v {
            deepinfer_strata::gguf::MetaValue::Str(s) => format!("{s:?}"),
            deepinfer_strata::gguf::MetaValue::Arr(items) => {
                let mut parts: Vec<String> = items
                    .iter()
                    .map(|x| match x {
                        deepinfer_strata::gguf::MetaValue::Str(s) => format!("{s:?}"),
                        other => format!("{other:?}"),
                    })
                    .collect();
                if parts.len() > 8 {
                    parts.truncate(8);
                    parts.push("...".into());
                }
                format!("[{}]", parts.join(", "))
            }
            other => format!("{other:?}"),
        };
        if text.len() > 110 {
            println!("  {k} = {}...", &text[..110]);
        } else {
            println!("  {k} = {text}");
        }
    }

    println!("\n== tensor directory ({} entries) ==", g.tensors.len());
    let mut per_type: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
    for t in &g.tensors {
        let e = per_type.entry(t.ty.name().to_string()).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.nbytes().unwrap_or(0);
    }
    for (ty, (n, bytes)) in &per_type {
        println!("  {ty}: {n} tensors, {bytes} bytes");
    }
    let filter = std::env::args().nth(2).unwrap_or_default();
    let matching: Vec<_> = g
        .tensors
        .iter()
        .filter(|t| filter.is_empty() || t.name.contains(&filter))
        .take(if filter.is_empty() { 12 } else { 2000 })
        .collect();
    for t in &matching {
        println!("  {} {:?} ty {:?} offset {}", t.name, &t.dims[..t.n_dims as usize], t.ty.name(), t.offset);
    }
    if filter.is_empty() {
        println!("  ... ({} more)", g.tensors.len().saturating_sub(12));
    }

    println!("\n== config ==");
    match config_from_gguf(&g) {
        Ok(c) => {
            println!(
                "layers {} (gdn {} / qsa {}), n_embd {}, hc {} (lr {}), vocab {}",
                c.n_layer,
                c.gdn_layers().len(),
                c.qsa_layers().len(),
                c.n_embd,
                c.hc,
                c.hc_lr,
                c.vocab
            );
            println!(
                "attn {}x{} kv {}, rope {} dims theta {} sections {:?}",
                c.n_head, c.head_dim, c.n_kv_head, c.n_rot, c.rope_theta, c.rope_sections
            );
            println!(
                "gdn k {}x{} v {}x{} conv {}, experts {} ({} used, ff {}, shared ff {})",
                c.k_heads, c.k_dim, c.v_heads, c.v_dim, c.d_conv, c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp
            );
            println!(
                "indexer {}x{} top {} kpool {} ({} pools)",
                c.idx_heads,
                c.idx_dim,
                c.idx_topk,
                c.kpool,
                c.n_top_pool()
            );
            if let Some(p) = &c.ple {
                println!(
                    "ple layer {} ngram {} heads {} ({} x {}) rows table, eos {}, conv {}",
                    p.layer, p.ngram, p.heads, p.heads, p.head_dim, p.eos, p.conv_kernel
                );
                println!(
                    "  multipliers {:?}, offsets {:?}, vocabs {:?}",
                    p.multipliers,
                    &p.offsets[..2.min(p.offsets.len())],
                    &p.vocabs[..2.min(p.vocabs.len())]
                );
            }
        }
        Err(e) => println!("config error: {e}"),
    }

    println!("\n== tokenizer ==");
    match Qwen4Tokenizer::from_gguf(&g) {
        Ok(t) => {
            println!("vocab {}, eos {}, specials {}", t.vocab_size(), t.eos_token_id(), {
                let s = t.special_pieces();
                s.len()
            });
            for (p, id) in t.special_pieces().iter().take(12) {
                println!("  special {p:?} = {id}");
            }
            let ids = t.encode("Hello world")?;
            let back = t.decode(&ids)?;
            println!("encode(\"Hello world\") = {ids:?} -> {back:?}");
        }
        Err(e) => println!("tokenizer error: {e}"),
    }
    Ok(())
}
