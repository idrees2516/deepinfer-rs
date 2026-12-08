//! Tier probe: read specific tensor rows through the tier and print them —
//! the byte-level cross-check against a Python dequant of the same file.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example tier_probe --release -- <model.gguf>
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::tensors::TensorMap;
use deepinfer_qwen4::tier::{Region, WeightTier};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: tier_probe <model.gguf>");
    let map = TensorMap::open(&path)?;
    let tier = WeightTier::open(&map.shards, 64 << 20)?;

    let probe = |name: &str, rows: &[u64], in_len: usize| -> Result<()> {
        let span = map.span(name)?;
        let r = Region::from_span(span)?;
        let mut out = vec![0.0f32; rows.len() * in_len];
        tier.gather_rows(&r, rows, &mut out)?;
        println!("{name} rows {rows:?} first 8: {:?}", &out[..8.min(out.len())]);
        Ok(())
    };

    probe("token_embd.weight", &[23], 64).ok();
    probe("output.weight", &[0], 64).ok();
    probe("blk.0.ssm_out.weight", &[0], 32).ok();
    probe("blk.0.attn_qkv_gate.weight", &[0], 96).ok();
    // A full-region dequant cross-check (the prefill path).
    let span = map.span("token_embd.weight")?;
    let r = Region::from_span(span)?;
    let mut full = vec![0.0f32; r.out_len * r.in_len];
    tier.dequant_region(&r, &mut full)?;
    println!("token_embd dequant row 23 first 8: {:?}", &full[23 * r.in_len..23 * r.in_len + 8]);
    Ok(())
}
