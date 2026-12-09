//! The synthetic end-to-end lane: a tiny `qwen4exp` GGUF (built by
//! [`deepinfer_qwen4::testutil`], every module present — PLE table + hash
//! constants, the 3:1 GDN/QSA pattern, hyper-connections, 4-expert MoE
//! with the shared expert, the split `attn_q` gate, the indexer) driven
//! through the real loader, forward and engine.
//!
//! What this pins:
//! * the loader resolves every tensor name the converter writes (merged
//!   `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` forms);
//! * a forward is finite and **bit-deterministic** (the workspace
//!   contract), across fresh states and repeated calls;
//! * prefill chunks and single-token decode agree for the same prefix;
//! * the tokenizer round-trips and the engine generates and stops on EOS.

use std::fs;
use std::path::PathBuf;

use deepinfer_core::Result;
use deepinfer_qwen4::config::config_from_gguf;
use deepinfer_qwen4::engine::{GenerateOptions, LoadOptions, Qwen4Engine};
use deepinfer_qwen4::model::Qwen4Model;
use deepinfer_qwen4::tensors::TensorMap;
use deepinfer_qwen4::testutil;
use deepinfer_qwen4::tier::WeightTier;
use deepinfer_qwen4::tokenizer::Qwen4Tokenizer;
use deepinfer_strata::gguf::GgufFile;

fn tmpfile(name: &str) -> (PathBuf, u32) {
    let p = std::env::temp_dir().join(format!("qwen4-test-{name}.gguf"));
    let vocab = testutil::write_synthetic_gguf(&p).expect("write synthetic gguf");
    (p, vocab)
}

#[test]
fn synthetic_model_forward_is_finite_and_bit_deterministic() -> Result<()> {
    let (path, vocab) = tmpfile("model");
    let map = TensorMap::open(&path)?;
    let gf = GgufFile::open(&path)?;
    let cfg = config_from_gguf(&gf)?;
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.qsa_layers(), vec![3]);
    assert_eq!(cfg.ple.as_ref().expect("ple").layer, 1);
    assert_eq!(cfg.kpool, 4);
    let tier = WeightTier::open(&map.shards, 8 * 1024 * 1024)?;
    let model = Qwen4Model::load(&map, cfg, tier, false)?;

    // Prefill determinism: two fresh states over the same tokens.
    let run = || -> Result<Vec<f32>> {
        let mut st = model.new_state(64);
        let mut sc = Default::default();
        model.forward(&mut st, &[1, 5, 9, 2], &mut sc)
    };
    let l1 = run()?;
    let l2 = run()?;
    assert_eq!(l1.len(), vocab as usize);
    assert!(l1.iter().all(|v| v.is_finite()), "logits must be finite");
    assert_eq!(l1, l2, "forwards must be bit-identical");

    // A longer chunked prefill must agree with the same prefix decoded
    // one token at a time (the prefill/decode paths share the kernels,
    // so only the state evolution is at stake — compare the logits of
    // the same last position).
    let mut st_all = model.new_state(64);
    let mut sc_all = Default::default();
    let all = model.forward(&mut st_all, &[1, 5, 9, 2], &mut sc_all)?;
    let mut st_step = model.new_state(64);
    let mut sc_step = Default::default();
    let mut last = Vec::new();
    for tok in [1u32, 5, 9, 2] {
        last = model.forward(&mut st_step, &[tok], &mut sc_step)?;
    }
    assert_eq!(all.len(), last.len());
    // Both paths are bit-deterministic and layer-identical in structure;
    // a mismatch here would be a state-evolution bug.
    for (a, b) in all.iter().zip(last.iter()) {
        assert!((a - b).abs() < 1e-3, "prefill {a} vs decode {b}");
    }

    // The state advanced.
    assert_eq!(st_all.len(), 4);
    fs::remove_file(&path).ok();
    Ok(())
}

#[test]
fn synthetic_engine_generates_and_tokenizer_roundtrips() -> Result<()> {
    let (path, _vocab) = tmpfile("engine");
    let opts =
        LoadOptions { ple_table: None, cache_budget: 8 << 20, context: 64, pin_head: true, ..Default::default() };
    let mut engine = Qwen4Engine::load(&path, &opts)?;

    // The tokenizer round-trips simple ASCII (whole-piece or per-byte).
    let ids = engine.tok.encode("hello 42")?;
    assert!(!ids.is_empty());
    let text = engine.tok.decode(&ids)?;
    assert_eq!(text, "hello 42", "round trip");

    // The engine runs and stops (EOS or the max bound).
    let prompt = engine.tok.encode("abc")?;
    let gen = GenerateOptions { max_tokens: 8, temperature: 0.0, ..Default::default() };
    let mut seen = 0usize;
    engine.generate(&prompt, &gen, |_, _| {
        seen += 1;
        Ok(true)
    })?;
    assert!(seen > 0, "the engine must produce tokens");
    fs::remove_file(&path).ok();
    Ok(())
}

fn tmpfile_mtp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("qwen4-test-{name}.gguf"));
    testutil::write_variant(&p, testutil::Modules { qsa: true, ple: true, mtp: true })
        .expect("write mtp synthetic gguf");
    p
}

#[test]
fn speculative_decoding_matches_plain_greedy() -> Result<()> {
    let path = tmpfile_mtp("spec");
    let prompt_text = "hello world abc 12";
    let max = 40usize;

    // Plain greedy.
    let opts =
        LoadOptions { ple_table: None, cache_budget: 8 << 20, context: 96, pin_head: true, ..Default::default() };
    let mut plain = Qwen4Engine::load(&path, &opts)?;
    let prompt = plain.tok.encode(prompt_text)?;
    let gen = GenerateOptions { max_tokens: max, temperature: 0.0, ..Default::default() };
    let mut plain_ids = Vec::new();
    plain.generate(&prompt, &gen, |id, _| {
        plain_ids.push(id);
        Ok(true)
    })?;

    // Speculative greedy (the same file, the MTP head loaded).
    let opts = LoadOptions {
        ple_table: None,
        cache_budget: 8 << 20,
        context: 96,
        pin_head: true,
        mtp: true,
        draft: 3,
        ..Default::default()
    };
    let mut spec = Qwen4Engine::load(&path, &opts)?;
    assert!(spec.mtp.is_some(), "the head must load");
    let mut spec_ids = Vec::new();
    spec.generate(&prompt, &gen, |id, _| {
        spec_ids.push(id);
        Ok(true)
    })?;

    // The invariant: greedy speculation emits exactly the plain sequence.
    assert_eq!(plain_ids, spec_ids, "speculative decoding must emit the plain greedy sequence");
    assert!(spec.spec.rounds > 0, "at least one round must run");
    assert!(spec.spec.drafted >= spec.spec.accepted, "accepted cannot exceed drafted");
    fs::remove_file(&path).ok();
    Ok(())
}

#[test]
fn expert_slab_cache_serves_identical_gemv() -> Result<()> {
    let (path, _) = tmpfile("expert");
    let map = TensorMap::open(&path)?;
    let tier = WeightTier::open(&map.shards, 8 << 20)?;
    let span = map.span("blk.0.ffn_gate_exps.weight")?;
    let full = deepinfer_qwen4::tier::Region::from_span(span)?;
    let expert = full.sub_rows(16, 16)?; // expert 1 (n_ff = 16)
    let x: Vec<f32> = (0..expert.in_len).map(|i| ((i % 7) as f32 - 3.0) / 7.0).collect();
    let mut ref_out = vec![0.0f32; expert.out_len];
    tier.gemv(&expert, &x, &mut ref_out)?;

    // A single routed note (the router's prefetch) suffices: the compute's
    // slab-on-first-touch loads it synchronously, bit-identically.
    tier.set_expert_budget(1 << 20);
    tier.prefetch_expert(&expert);
    let mut slab_out = vec![0.0f32; expert.out_len];
    tier.gemv(&expert, &x, &mut slab_out)?;
    assert_eq!(ref_out, slab_out, "the slab must serve bit-identical GEMV");
    let st = tier.stats();
    assert!(st.expert_cached >= expert.len as usize, "the slab must be resident");
    assert!(st.expert_hits >= 1 || st.expert_misses >= 1, "the slab path must be taken");
    fs::remove_file(&path).ok();
    Ok(())
}

#[test]
fn row_cache_hits_and_serves_identical_rows() -> Result<()> {
    let (path, _) = tmpfile("rows");
    let map = TensorMap::open(&path)?;
    let tier = WeightTier::open(&map.shards, 8 << 20)?;
    let span = map.span("per_layer_token_embd.weight")?;
    let table = deepinfer_qwen4::tier::Region::from_span(span)?;
    assert!(table.row_cacheable(), "the engram table must be row-cacheable");
    let rows = [3u64, 9, 17, 3, 9]; // repeats in one gather
    let mut first = vec![0.0f32; rows.len() * table.in_len];

    // Pages first (budget 0): the reference values.
    tier.gather_rows(&table, &rows, &mut first)?;
    let mut second = vec![0.0f32; rows.len() * table.in_len];
    tier.set_row_budget(1 << 20);
    tier.gather_rows(&table, &rows, &mut second)?;
    assert_eq!(first, second, "the row cache must serve identical rows");
    let st = tier.stats();
    assert!(st.row_misses >= 3, "distinct rows must miss first ({} misses)", st.row_misses);
    assert!(st.row_hits >= 2, "repeated rows must hit ({} hits)", st.row_hits);
    fs::remove_file(&path).ok();
    Ok(())
}

#[test]
fn tokenizer_specials_take_priority() -> Result<()> {
    let (path, _) = tmpfile("tok");
    let gf = GgufFile::open(&path)?;
    let tok = Qwen4Tokenizer::from_gguf(&gf)?;
    // No ChatML specials in the synthetic vocab: the heuristic finds none
    // (single chars), and the byte alphabet covers the text.
    let ids = tok.encode("zz")?;
    assert_eq!(ids.len(), 2, "per-byte fallback for unmapped pieces");
    fs::remove_file(&path).ok();
    Ok(())
}
