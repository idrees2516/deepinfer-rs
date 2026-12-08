//! The generation engine: load a GGUF (with the optional `--ple` table
//! swap), prefill in bounded chunks, decode with deterministic sampling
//! (greedy, or temperature/top-k/top-p through the workspace's Philox).

use std::path::{Path, PathBuf};

use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Result};
use deepinfer_strata::gguf::GgufFile;

use crate::config::{config_from_gguf, Qwen4Config};
use crate::model::{ModelScratch, Qwen4Model, SeqState};
use crate::tensors::TensorMap;
use crate::tier::WeightTier;
use crate::tokenizer::Qwen4Tokenizer;

/// The prefill chunk bound (activation memory stays bounded on small
/// machines; larger chunks amortize the weight dequant better).
pub const PREFILL_CHUNK: usize = 64;

/// Load options.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// The `--ple` engram table override (another GGUF holding just
    /// `per_layer_token_embd`); the model's own table shard may be absent.
    pub ple_table: Option<PathBuf>,
    /// The unpinned tier cache budget in bytes.
    pub cache_budget: usize,
    /// The context window to allocate (QSA caches are sized by it).
    pub context: usize,
    /// Pin the lm head resident (default true — the head is read every
    /// token, streaming it would dominate decode time).
    pub pin_head: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { ple_table: None, cache_budget: 1400 * 1024 * 1024, context: 4096, pin_head: true }
    }
}

/// Sampling options.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Max new tokens.
    pub max_tokens: usize,
    /// Temperature (≤ 0 → greedy).
    pub temperature: f32,
    /// Top-k (0 → off).
    pub top_k: usize,
    /// Top-p (1.0 → off).
    pub top_p: f32,
    /// The deterministic RNG seed.
    pub seed: u64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        GenerateOptions { max_tokens: 64, temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0 }
    }
}

/// A loaded model + tokenizer + one sequence.
pub struct Qwen4Engine {
    /// The model.
    pub model: Qwen4Model,
    /// The tokenizer (read out of the same GGUF).
    pub tok: Qwen4Tokenizer,
    /// The configuration (a copy for convenience).
    pub cfg: Qwen4Config,
    state: SeqState,
    scratch: ModelScratch,
}

impl Qwen4Engine {
    /// Loads the model at `path` (any shard of a split set, or a single
    /// GGUF), with the table override and tier budget from `opts`.
    ///
    /// # Errors
    /// Every loader error names the file, the missing tensor or the bad
    /// shape (see [`TensorMap::open`], [`config_from_gguf`],
    /// [`Qwen4Model::load`]).
    pub fn load(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Qwen4Engine> {
        let map = match &opts.ple_table {
            Some(ple) => TensorMap::open_with_ple_table(path.as_ref(), ple)?,
            None => TensorMap::open(path.as_ref())?,
        };
        ensure!(!map.shards.is_empty(), InvalidArgument, "no shards to load");
        let gf = GgufFile::open(&map.shards[0])?;
        let cfg = config_from_gguf(&gf)?;
        let tok = Qwen4Tokenizer::from_gguf(&gf)?;
        let tier = WeightTier::open(&map.shards, opts.cache_budget)?;
        let model = Qwen4Model::load(&map, cfg, tier, opts.pin_head)?;
        let cfg = model.cfg.clone();
        let state = model.new_state(opts.context);
        Ok(Qwen4Engine { model, tok, cfg, state, scratch: ModelScratch::default() })
    }

    /// The number of tokens processed so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state.len()
    }

    /// Whether no tokens have been processed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    /// Runs `tokens` through the model (the prefill path chunks them) and
    /// returns the last position's logits.
    ///
    /// # Errors
    /// Forward errors (context overflow, tier errors).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), InvalidArgument, "prefill needs tokens");
        let mut logits = Vec::new();
        let mut rest = tokens;
        while !rest.is_empty() {
            let n = rest.len().min(PREFILL_CHUNK);
            logits = self.model.forward(&mut self.state, &rest[..n], &mut self.scratch)?;
            rest = &rest[n..];
        }
        Ok(logits)
    }

    /// One decode step over `token` (returns its logits).
    ///
    /// # Errors
    /// Forward errors.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.model.forward(&mut self.state, &[token], &mut self.scratch)
    }

    /// Generates up to `opts.max_tokens` new tokens after `prompt`,
    /// calling `on_token` with each new token id and its decoded text;
    /// stops on EOS or when the callback returns `false`.
    ///
    /// # Errors
    /// Tokenizer and forward errors.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        mut on_token: impl FnMut(u32, &str) -> Result<bool>,
    ) -> Result<()> {
        let mut logits = self.prefill(prompt)?;
        let mut rng = Philox::new(opts.seed, 0);
        let eos = self.tok.eos_token_id();
        for _ in 0..opts.max_tokens {
            let next = sample(&logits, opts, &mut rng);
            if next == eos {
                break;
            }
            let text = self.tok.decode(&[next])?;
            if !on_token(next, &text)? {
                break;
            }
            // The next forward's embedding + engram rows are known now.
            self.model.prefetch_token_paths(&self.state, next);
            logits = self.step(next)?;
        }
        Ok(())
    }

    /// The ChatML prompt ids for a user turn plus the assistant prefix.
    #[must_use]
    pub fn chat_prompt_ids(&self, user: &str) -> Vec<u32> {
        self.tok.chat_prompt(user).1
    }

    /// A tier stats snapshot.
    #[must_use]
    pub fn tier_stats(&self) -> crate::tier::TierStats {
        self.model.tier.stats()
    }
}

/// Deterministic sampling: greedy at `temperature <= 0`, else
/// temperature-softmax with top-k / top-p through the Philox stream.
fn sample(logits: &[f32], opts: &GenerateOptions, rng: &mut Philox) -> u32 {
    if opts.temperature <= 0.0 || logits.is_empty() {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best as u32;
    }
    // Temperature + top-k.
    let inv_t = 1.0 / opts.temperature;
    let mut scored: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v * inv_t)).collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    if opts.top_k > 0 {
        scored.truncate(opts.top_k);
    }
    // Top-p.
    let max = scored.first().map(|(_, v)| *v).unwrap_or(0.0);
    let exps: Vec<f32> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
    let total: f64 = exps.iter().map(|v| f64::from(*v)).sum();
    let mut cum = 0.0f64;
    let mut cut = scored.len();
    for (i, e) in exps.iter().enumerate() {
        cum += f64::from(*e);
        if cum / total >= opts.top_p as f64 {
            cut = i + 1;
            break;
        }
    }
    scored.truncate(cut);
    let max = scored.first().map(|(_, v)| *v).unwrap_or(0.0);
    let exps: Vec<f32> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
    let total: f64 = exps.iter().map(|v| f64::from(*v)).sum();
    let r = rng.next_f64() * total;
    let mut acc = 0.0f64;
    for ((i, _), e) in scored.iter().zip(exps.iter()) {
        acc += f64::from(*e);
        if r <= acc {
            return *i as u32;
        }
    }
    scored.last().map(|(i, _)| *i as u32).unwrap_or(0)
}
