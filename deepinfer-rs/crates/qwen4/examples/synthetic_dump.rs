//! Writes the synthetic tiny `qwen4exp` GGUF to a path — the fixture for
//! cross-checks against llama.cpp (the reference engine runs the same
//! bytes).
//!
//! ```text
//! cargo run -p deepinfer-qwen4 --example synthetic_dump -- /tmp/tiny.gguf
//! ```

use deepinfer_core::Result;
use deepinfer_qwen4::testutil::{write_synthetic_gguf, write_variant, Modules};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "/tmp/tiny-qwen4exp.gguf".to_string());
    let variant = args.next().unwrap_or_default();
    let modules = match variant.as_str() {
        "gdn" => Modules { qsa: false, ple: false, mtp: false },
        "gdn-qsa" => Modules { qsa: true, ple: false, mtp: false },
        "mtp" => Modules { qsa: true, ple: true, mtp: true },
        _ => Modules::default(),
    };
    let vocab = if variant.is_empty() {
        write_synthetic_gguf(std::path::Path::new(&path))?
    } else {
        write_variant(std::path::Path::new(&path), modules)?
    };
    println!("wrote {path} (variant {variant:?}, vocab {vocab})");
    Ok(())
}
