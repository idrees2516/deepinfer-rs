//! The DeepInfer-to-tessera model bridge (run through
//! `scripts/tessera-bridge.sh`; see `docs/TESSERA.md`).
//!
//! What this binary does, end to end:
//!
//! 1. Loads **our** model configuration (an HF-style `config.json`, or
//!    the V4.1-Flash defaults).
//! 2. Maps it through **our** mapping code
//!    (`deepinfer_tessera::config_map`) — the same code the server
//!    uses — printing the per-feature coverage report.
//! 3. Constructs the **real** `tessera_models::mla::Config` from the
//!    mapped description and traces it with the **real** tessera
//!    tracer (`mla::program` / `mla::stepper`).
//! 4. Runs tessera's own graph verifier over both graphs, emits their
//!    JSON form plus the graph hash, and writes our side's bridge
//!    artifacts (the mapped configuration and the weights binding
//!    manifest) next to them.
//!
//! The emitted graph JSON is what the tessera backend stack
//! (`tessera-lower` → per-backend rules → `tessera-run` /
//! `tessera-run-device` / `tessera-interp`) executes on Metal, ROCm,
//! CUDA or the host — the "our models on any hardware" leg of the
//! integration. Because the bridge runs the real mapping against the
//! real tracer and the real verifier, any upstream tessera change
//! that breaks the description contract fails here, loudly.

use std::path::PathBuf;

use deepinfer_runtime::config::ModelConfig;
use deepinfer_tessera::config_map::{map_model_config, MapOptions, TesseraMlaConfig};
use deepinfer_tessera::manifest::{build_manifest, validate_manifest};
use tessera_graph::verify;
use tessera_models::mla;
use tessera_models::{Stack, Steps};

fn main() {
    let mut config_path: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from("target/tessera-bridge");
    let mut max_seqs = 64u64;
    let mut max_context = 32 * 1024u64;
    let mut rotated = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_default();
        match flag.as_str() {
            "--config" => config_path = Some(PathBuf::from(value())),
            "--out" => out_dir = PathBuf::from(value()),
            "--max-seqs" => max_seqs = value().parse().unwrap_or(64),
            "--max-context" => max_context = value().parse().unwrap_or(32 * 1024),
            "--rotated" => rotated = true,
            other => {
                eprintln!("tessera-bridge: unknown flag {other:?}");
                eprintln!("usage: tessera-bridge [--config <config.json>] [--out <dir>] [--max-seqs <n>] [--max-context <n>] [--rotated]");
                std::process::exit(2);
            }
        }
    }

    // 1. Our configuration.
    let cfg = match &config_path {
        Some(path) => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("tessera-bridge: read {}: {e}", path.display());
                std::process::exit(1);
            });
            let json = deepinfer_core::json::Json::parse(&text).unwrap_or_else(|e| {
                eprintln!("tessera-bridge: parse {}: {e}", path.display());
                std::process::exit(1);
            });
            ModelConfig::from_json(&json).unwrap_or_else(|e| {
                eprintln!("tessera-bridge: config: {e}");
                std::process::exit(1);
            })
        }
        None => {
            // The empty object parses to the documented V4.1-Flash
            // defaults.
            let json = deepinfer_core::json::Json::parse("{}").expect("empty json");
            ModelConfig::from_json(&json).unwrap_or_else(|e| {
                eprintln!("tessera-bridge: defaults: {e}");
                std::process::exit(1);
            })
        }
    };

    // 2. Our mapping + the coverage report.
    let (mapped, report) = map_model_config(
        &cfg,
        &MapOptions {
            max_seqs,
            max_context,
        },
    )
    .unwrap_or_else(|e| {
        eprintln!("tessera-bridge: map: {e}");
        std::process::exit(1);
    });
    println!("== coverage report ==");
    for entry in &report.entries {
        println!("  {:<10} {}", entry.status_str(), entry.what);
        println!("             {}", entry.note);
    }
    println!(
        "  {} covered, {} approximated, {} pending",
        report.count(deepinfer_tessera::config_map::Coverage::Covered),
        report.count(deepinfer_tessera::config_map::Coverage::Approximated),
        report.count(deepinfer_tessera::config_map::Coverage::Pending),
    );

    // 3. The real tessera description and tracer.
    let their = their_config(&mapped);
    let (forward, step) = if rotated {
        (
            mla::program::<mla::RotatedMoe>(&their),
            mla::stepper::<mla::RotatedMoe>(&their),
        )
    } else {
        (
            mla::program::<mla::Moe>(&their),
            mla::stepper::<mla::Moe>(&their),
        )
    };

    // 4. Verify with tessera's own verifier, then emit.
    for (name, graph) in [("forward", &forward), ("step", &step)] {
        if let Err(e) = verify(graph) {
            eprintln!("tessera-bridge: tessera verify rejected the {name} graph: {e}");
            std::process::exit(1);
        }
    }
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| {
        eprintln!("tessera-bridge: mkdir {}: {e}", out_dir.display());
        std::process::exit(1);
    });
    write(
        &out_dir.join("graph-forward.json"),
        &forward.to_json(),
        "tessera forward graph (v4 JSON form)",
    );
    write(
        &out_dir.join("graph-step.json"),
        &step.to_json(),
        "tessera step (decode) graph (v4 JSON form)",
    );
    write(
        &out_dir.join("tessera-mla-config.json"),
        &mapped.to_json().to_json_string(),
        "our mapped description (the bridge input form)",
    );
    let manifest = build_manifest(&cfg);
    if let Err(e) = validate_manifest(&manifest, &cfg) {
        eprintln!("tessera-bridge: manifest: {e}");
        std::process::exit(1);
    }
    write(
        &out_dir.join("weights-manifest.json"),
        &manifest.to_json().to_json_string(),
        "our weights binding manifest",
    );
    println!("== graphs ==");
    println!(
        "  forward: {} nodes, {} weights, {} dims, hash {:016x}",
        forward.nodes.len(),
        forward.weights.len(),
        forward.dims.len(),
        forward.hash()
    );
    println!(
        "  step:    {} nodes, {} weights, hash {:016x}",
        step.nodes.len(),
        step.weights.len(),
        step.hash()
    );
    println!(
        "  wrote {} (verified by tessera's own verifier; steps: {})",
        out_dir.display(),
        match their.stack.steps {
            Steps::Plain => "plain",
            Steps::Scored => "scored",
            Steps::Masked => "masked",
        }
    );
}

/// Builds the real tessera `mla::Config` from our mapped description.
fn their_config(m: &TesseraMlaConfig) -> mla::Config {
    mla::Config {
        stack: Stack::sized(
            [m.vocab, m.hidden, m.layers, m.heads, m.head_dim, m.ffn],
            m.max_seqs,
            m.max_context,
        ),
        dense_layers: m.dense_layers,
        nope: m.nope,
        rope: m.rope,
        rope_theta: m.rope_theta,
        q_latent: m.q_latent,
        latent: m.latent,
        dense_ffn: m.dense_ffn,
        experts: m.experts,
        top_k: m.top_k,
        route_scale: m.route_scale,
        index: m.index.map(|ix| mla::Index {
            heads: ix.heads,
            dim: ix.dim,
            keep: ix.keep,
            every: ix.every,
            rope_interleave: ix.rope_interleave,
        }),
        eps: m.eps,
        multimodal: m.multimodal,
    }
}

fn write(path: &std::path::Path, text: &str, what: &str) {
    std::fs::write(path, text).unwrap_or_else(|e| {
        eprintln!("tessera-bridge: write {} ({what}): {e}", path.display());
        std::process::exit(1);
    });
}
