//! Writes the synthetic tiny `qwen4exp` GGUF to a path — the fixture for
//! cross-checks against llama.cpp (the reference engine runs the same
//! bytes).
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example synthetic_dump -- /tmp/tiny.gguf
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::testutil::write_synthetic_gguf;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "/tmp/tiny-qwen4exp.gguf".to_string());
    let vocab = write_synthetic_gguf(std::path::Path::new(&path))?;
    println!("wrote {path} (vocab {vocab})");
    Ok(())
}
