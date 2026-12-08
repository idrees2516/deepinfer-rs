//! Requantizes the dense per-layer tensors of a qwen4exp GGUF to Q4_K
//! (everything else — experts, Engram table, embeddings, norms, lm head —
//! copies byte-verbatim), writing a single-file GGUF. The
//! constrained-hardware move: the dense sweep must fit the out-of-core
//! page cache.
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example requant_dense --release -- <in.gguf> <out.gguf>
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::requant::requant_dense;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let src = args.next().expect("usage: requant_dense <in.gguf> <out.gguf>");
    let dst = args.next().expect("usage: requant_dense <in.gguf> <out.gguf>");
    println!("requantizing dense tensors of {src} -> {dst} (Q4_K) ...");
    requant_dense(std::path::Path::new(&src), std::path::Path::new(&dst))?;
    println!("done: {dst}");
    Ok(())
}
