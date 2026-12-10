//! The generation engine: load a GGUF (with the optional `--ple` table
//! swap), prefill in bounded chunks, decode with deterministic sampling
//! (greedy, or temperature/top-k/top-p through the workspace's Philox) —
//! and, when the file ships an MTP head, greedy **speculative decoding**:
//! the head drafts, the trunk verifies in one batch, the rejected tail
//! rolls back (snapshot + state-only replay), so each weight sweep
//! amortizes over every accepted token.

use std::path::{Path, PathBuf};

use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Result};
use deepinfer_strata::gguf::GgufFile;

use crate::config::{config_from_gguf, Qwen4Config};
use crate::model::{LogitsMode, ModelScratch, Qwen4Model, SeqState};
use crate::mtp::{self, MtpScratch, MtpState, MtpWeights};
use crate::tensors::TensorMap;
use crate::tier::WeightTier;
use crate::tokenizer::Qwen4Tokenizer;

/// The prefill chunk bound (activation memory stays bounded on small
/// machines; larger chunks amortize the weight dequant better).
pub const PREFILL_CHUNK: usize = 64;

/// The MTP catch-up chunk bound (the head replays committed tokens with
/// the target's h rows in bounded chunks).
const MTP_CATCHUP_CHUNK: usize = 32;

/// The expert-slab budget held during prefill (raised to the configured
/// value once the prefill's GEMM transients are through). One prompt
/// chunk's per-layer routed union runs ~400-500 MiB (23 tokens x top-8
/// over 256 experts ≈ 130-200 distinct experts x ~2.65 MiB); a budget
/// under the union thrashed **inside a single layer's sweep** and
/// re-read slabs the same layer wanted again (measured 28.1 GiB of
/// prefill reads at 96 MiB, 23.6 GiB at 384 MiB — the union itself is
/// the floor). 512 MiB holds one layer's union resident until the layer
/// completes, with headroom for the ~64 MiB GEMM transients on 3.9 GiB
/// of RAM.
const EXPERT_PREFILL_BUDGET: usize = 512 * 1024 * 1024;

/// Load options.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// A LookAtMyQuant pack directory (a `qwen4-packed-1-split`); when
    /// set, the weights load from the pack instead of a GGUF and
    /// `ple_table` / `cache_budget` apply to the pack's readers.
    pub lamq: Option<PathBuf>,
    /// The `--ple` engram table override (another GGUF holding just
    /// `per_layer_token_embd`); the model's own table shard may be absent.
    pub ple_table: Option<PathBuf>,
    /// The unpinned tier page-cache budget in bytes.
    pub cache_budget: usize,
    /// The expert-slab cache budget in bytes (the routed-expert working
    /// set stays resident above the page cache; 0 disables).
    pub expert_cache: usize,
    /// The row-cache budget in bytes (engram / embedding rows; 0 disables).
    pub row_cache: usize,
    /// The context window to allocate (QSA caches are sized by it).
    pub context: usize,
    /// Pin the lm head resident (default true — the head is read every
    /// token, streaming it would dominate decode time).
    pub pin_head: bool,
    /// Load the MTP head and run speculative decoding when greedy.
    pub mtp: bool,
    /// How many tokens the MTP head drafts per round.
    pub draft: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            lamq: None,
            ple_table: None,
            // The measured stack on the 3.9 GB sandbox: the dense sweep
            // (~1.15 GB) fits the page budget with the experts off the
            // pages, and the slab budget holds one token's routed set
            // (~588 MB) so re-selected experts stop re-reading.
            cache_budget: 1000 * 1024 * 1024,
            expert_cache: 700 * 1024 * 1024,
            row_cache: 32 * 1024 * 1024,
            context: 4096,
            pin_head: true,
            mtp: false,
            draft: 3,
        }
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

/// Speculative-decoding stats.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecStats {
    /// Verification rounds run.
    pub rounds: usize,
    /// Tokens the MTP head drafted.
    pub drafted: usize,
    /// Drafted tokens the trunk accepted.
    pub accepted: usize,
    /// Tokens emitted (the anchor samples plus the accepted drafts).
    pub emitted: usize,
    /// Partial-accept rounds (state rolled back and replayed).
    pub rollbacks: usize,
    /// Verification rounds per draft depth (index = depth; `[0]` counts
    /// the plain greedy rounds the controller fell back to).
    pub depth_rounds: [usize; 5],
}

impl SpecStats {
    /// The mean accepted length per round (anchor included).
    #[must_use]
    pub fn mean_len(&self) -> f32 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.emitted as f32) / (self.rounds as f32)
        }
    }
}

/// The loaded MTP head with its own state and scratch.
pub struct MtpHead {
    /// The resolved weights.
    pub w: MtpWeights,
    st: MtpState,
    sc: MtpScratch,
    /// Draft tokens per round.
    pub draft: usize,
}

/// A loaded model + tokenizer + one sequence.
pub struct Qwen4Engine {
    /// The model.
    pub model: Qwen4Model,
    /// The tokenizer (read out of the same GGUF).
    pub tok: Qwen4Tokenizer,
    /// The configuration (a copy for convenience).
    pub cfg: Qwen4Config,
    /// The MTP head, when the file ships one and it was requested.
    pub mtp: Option<MtpHead>,
    state: SeqState,
    scratch: ModelScratch,
    /// The configured expert-slab budget (raised after prefill).
    expert_budget: usize,
    /// The last speculative stats (zero until a spec run).
    pub spec: SpecStats,
}

impl Qwen4Engine {
    /// Loads the model at `path` (any shard of a split set, or a single
    /// GGUF), with the table override and tier budgets from `opts`.
    ///
    /// # Errors
    /// Every loader error names the file, the missing tensor or the bad
    /// shape (see [`TensorMap::open`], [`config_from_gguf`],
    /// [`Qwen4Model::load`]).
    pub fn load(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Qwen4Engine> {
        if let Some(dir) = &opts.lamq {
            return Self::load_lamq(dir, path, opts);
        }
        let map = match &opts.ple_table {
            Some(ple) => TensorMap::open_with_ple_table(path.as_ref(), ple)?,
            None => TensorMap::open(path.as_ref())?,
        };
        ensure!(!map.shards.is_empty(), InvalidArgument, "no shards to load");
        let gf = GgufFile::open(&map.shards[0])?;
        let cfg = config_from_gguf(&gf)?;
        let tok = Qwen4Tokenizer::from_gguf(&gf)?;
        let tier = WeightTier::open(&map.shards, opts.cache_budget)?;
        // The expert slab budget starts small: the prefill's GEMM
        // transients ride on top of the caches, and the admission sketch
        // only settles after the prompt anyway. `generate` raises it to
        // the configured budget once the prefill is through.
        tier.set_expert_budget(opts.expert_cache.min(EXPERT_PREFILL_BUDGET));
        tier.set_row_budget(opts.row_cache);
        let model = Qwen4Model::load(&map, cfg, tier, opts.pin_head)?;
        let cfg = model.cfg.clone();
        let mtp = if opts.mtp {
            let w = MtpWeights::load(&map, &cfg, &model.tier)?;
            let st = MtpState::new(&cfg, opts.context, &w);
            Some(MtpHead { w, st, sc: MtpScratch::default(), draft: opts.draft })
        } else {
            None
        };
        let state = model.new_state(opts.context);
        Ok(Qwen4Engine {
            model,
            tok,
            cfg,
            mtp,
            state,
            scratch: ModelScratch::default(),
            expert_budget: opts.expert_cache,
            spec: SpecStats::default(),
        })
    }

    /// Loads a LookAtMyQuant pack (`dir`) — the GGUF `path` supplies only
    /// the tokenizer (the packs ship the same tokenizer as the model).
    ///
    /// # Errors
    /// Pack and tokenizer errors.
    fn load_lamq(dir: &Path, _path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Qwen4Engine> {
        let eos = 248_044;
        let tok = Qwen4Tokenizer::from_tokenizer_json(&dir.join("tokenizer.json"), eos)?;
        let empty: [std::path::PathBuf; 0] = [];
        let tier = WeightTier::open(&empty, 16 * 1024 * 1024)?;
        let lopts = crate::lamq::loader::LamqOptions {
            dir: dir.to_path_buf(),
            router_mode: std::env::var("LAMQ_ROUTER").unwrap_or_else(|_| "stock".into()),
            ple_pin_bytes: std::env::var("LAMQ_PLE_PIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|mb| mb * 1024 * 1024).unwrap_or(256 * 1024 * 1024),
            cold_cache_bytes: opts.expert_cache.max(256 * 1024 * 1024),
        };
        let model = crate::lamq::loader::load(dir, &lopts, &tier)?;
        let cfg = model.cfg.clone();
        let state = model.new_state(opts.context);
        Ok(Qwen4Engine {
            model,
            tok,
            cfg,
            mtp: None,
            state,
            scratch: ModelScratch::default(),
            expert_budget: opts.expert_cache,
            spec: SpecStats::default(),
        })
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
    /// stops on EOS or when the callback returns `false`. Greedy decoding
    /// with the MTP head loaded runs the speculative path (the emitted
    /// sequence is identical to plain greedy — the invariant the
    /// synthetic suite pins).
    ///
    /// # Errors
    /// Tokenizer and forward errors.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        mut on_token: impl FnMut(u32, &str) -> Result<bool>,
    ) -> Result<()> {
        if self.mtp.is_some() && opts.temperature <= 0.0 {
            return self.generate_spec(prompt, opts, &mut on_token);
        }
        let mut logits = self.prefill(prompt)?;
        self.model.tier.set_expert_budget(self.expert_budget);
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
    /// The greedy speculative loop: the MTP head drafts, the trunk
    /// verifies the anchor plus every draft in one batch, the accepted
    /// prefix commits and the rejected tail rolls back (GDN/PLE snapshot
    /// restore + a state-only replay of the accepted tokens). The emitted
    /// sequence is identical to plain greedy decoding.
    ///
    /// The **draft depth adapts** (basalt's spec-controller shape): every
    /// round picks the depth whose measured tokens-per-cost EMA is best
    /// — probing each depth once before exploiting, re-probing on a slow
    /// rotation as the context grows — with depth 0 (the plain greedy
    /// anchor round) always in the running, so speculation self-disables
    /// when the verify batch's expert union stops paying for itself on
    /// this box. The MTP catch-up runs **lazily**: committed tokens wait
    /// in a pending buffer that flushes (in bounded chunks) only when a
    /// drafting round actually needs the head's state.
    ///
    /// # Errors
    /// Tokenizer and forward errors.
    fn generate_spec(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        on_token: &mut dyn FnMut(u32, &str) -> Result<bool>,
    ) -> Result<()> {
        let expert_budget = self.expert_budget;
        let Qwen4Engine { model, tok, mtp, state, scratch, .. } = self;
        let head = mtp.as_mut().expect("generate_spec: the caller checked the mtp head");
        let eos = tok.eos_token_id();
        let hcd = model.cfg.hc_dim();

        // --- prefill (with the h rows) + the MTP catch-up over the prompt
        let mut rest = prompt;
        let mut logits = Vec::new();
        let mut h_rows: Vec<f32> = Vec::new();
        while !rest.is_empty() {
            let n = rest.len().min(PREFILL_CHUNK);
            let out = model.forward_ex(state, &rest[..n], scratch, LogitsMode::Last)?;
            logits = out.logits_last;
            h_rows.extend_from_slice(&out.h_all);
            rest = &rest[n..];
        }
        model.tier.set_expert_budget(expert_budget);
        // h(q-1) for the first draft step.
        let mut h_anchor = h_rows[(h_rows.len() - hcd)..].to_vec();
        {
            // Position 0 pairs with zeros; every later position r pairs
            // with the target's h row at r-1.
            let mut h_in = vec![0.0f32; hcd];
            h_in.extend_from_slice(&h_rows[..h_rows.len() - hcd]);
            let mut pos = 0usize;
            for chunk in prompt.chunks(MTP_CATCHUP_CHUNK) {
                let h_chunk = &h_in[pos * hcd..(pos + chunk.len()) * hcd];
                mtp::forward_chunk(
                    &model.tier,
                    &head.w,
                    &model.cfg,
                    &mut head.st,
                    &mut head.sc,
                    &model.embed,
                    &model.rope,
                    chunk,
                    h_chunk,
                    pos,
                )?;
                pos += chunk.len();
            }
        }

        let mut ctl = SpecCtl::new();
        // The lazy catch-up: committed tokens (with their pairing h
        // rows) not yet replayed through the head.
        let mut pend_toks: Vec<u32> = Vec::new();
        let mut pend_h: Vec<f32> = Vec::new();
        let mut pend_pos = prompt.len();
        let mut stats = SpecStats::default();
        let mut emitted = 0usize;
        while emitted < opts.max_tokens {
            let t_round = std::time::Instant::now();
            // --- the anchor token: the trunk's own greedy sample -----------
            let id_last = argmax(&logits);
            if id_last == eos {
                break;
            }
            let text = tok.decode(&[id_last])?;
            if !on_token(id_last, &text)? {
                break;
            }
            emitted += 1;
            model.prefetch_token_paths(state, id_last);

            let n_draft = ctl.next_k(head.draft);
            // The deferred catch-up flushes only when this round drafts.
            if n_draft > 0 && !pend_toks.is_empty() {
                let mut local = 0usize;
                let mut pos = pend_pos;
                for chunk in pend_toks.chunks(MTP_CATCHUP_CHUNK) {
                    let h_chunk = &pend_h[local * hcd..(local + chunk.len()) * hcd];
                    mtp::forward_chunk(
                        &model.tier,
                        &head.w,
                        &model.cfg,
                        &mut head.st,
                        &mut head.sc,
                        &model.embed,
                        &model.rope,
                        chunk,
                        h_chunk,
                        pos,
                    )?;
                    local += chunk.len();
                    pos += chunk.len();
                }
                pend_toks.clear();
                pend_h.clear();
                pend_pos = pos;
            }

            // --- draft: n tokens off the MTP head ---------------------------
            let q = state.len();
            let h_pair = h_anchor.clone();
            let mut drafts = Vec::with_capacity(n_draft);
            let mut h_cur = h_anchor;
            let mut tok_cur = id_last;
            for pos in q..q + n_draft {
                let h_out = mtp::forward_chunk(
                    &model.tier,
                    &head.w,
                    &model.cfg,
                    &mut head.st,
                    &mut head.sc,
                    &model.embed,
                    &model.rope,
                    &[tok_cur],
                    &h_cur,
                    pos,
                )?;
                let lg = mtp::logits_for(&model.tier, &head.w, &model.cfg, &mut head.sc, &model.lm_head, &h_out)?;
                let d = argmax(&lg);
                // Warm the draft's own paths (the trunk verify reads them).
                let mut tail: Vec<u32> = state.tokens[state.tokens.len().saturating_sub(2)..].to_vec();
                tail.push(id_last);
                tail.extend_from_slice(&drafts);
                model.prefetch_paths(&tail, d);
                drafts.push(d);
                h_cur = h_out;
                tok_cur = d;
            }

            // --- verify: the trunk over [anchor, drafts] in one batch -------
            let mut batch = Vec::with_capacity(n_draft + 1);
            batch.push(id_last);
            batch.extend_from_slice(&drafts);
            let t0 = state.len();
            let snap_gdn = state.gdn.clone();
            let snap_ple = state.ple.clone();
            let out = model.forward_ex(state, &batch, scratch, LogitsMode::All)?;
            let mut a = 0usize;
            while a < n_draft && argmax(&out.logits_all[a]) == drafts[a] {
                a += 1;
            }
            // The next round's anchor + logits.
            h_anchor = out.h_all[a * hcd..(a + 1) * hcd].to_vec();
            logits = out.logits_all[a].clone();

            // --- commit the accepted prefix ----------------------------------
            let mut stopped = false;
            for &d in &drafts[..a] {
                if d == eos || emitted >= opts.max_tokens {
                    stopped = true;
                    break;
                }
                let text = tok.decode(&[d])?;
                if !on_token(d, &text)? {
                    stopped = true;
                }
                emitted += 1;
                if stopped {
                    break;
                }
            }
            stats.rounds += 1;
            stats.drafted += n_draft;
            stats.accepted += a;
            stats.emitted = emitted;
            stats.depth_rounds[n_draft.min(4)] += 1;
            if a < n_draft {
                stats.rollbacks += 1;
            }
            if stopped {
                break;
            }

            // --- roll the trunk back to the accepted prefix, replay state-only
            if a < n_draft {
                state.tokens.truncate(t0);
                state.gdn = snap_gdn;
                state.ple = snap_ple;
                let replay: Vec<u32> = batch[..a + 1].to_vec();
                model.forward_ex(state, &replay, scratch, LogitsMode::None)?;
            }

            // --- the lazy catch-up buffer grows by the committed tokens ----
            // [id_last@q, d_0@q+1 .. d_{a-1}@q+a] pair with
            // [h(q-1), h(q) .. h(q+a-1)].
            pend_h.extend_from_slice(&h_pair);
            for r in 0..a {
                pend_h.extend_from_slice(&out.h_all[r * hcd..(r + 1) * hcd]);
            }
            pend_toks.extend_from_slice(&batch[..a + 1]);

            // The round's cost includes everything the depth paid for its
            // tokens: the deferred catch-up flush, drafting, the verify
            // batch and the rollback replay.
            ctl.note(n_draft, t_round.elapsed().as_secs_f64() * 1e3, (a + 1) as f64);
        }
        self.spec = stats;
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

/// The greedy argmax (ties to the lower id — the same rule as
/// [`sample`]).
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

/// The adaptive speculative-depth controller (basalt's spec controller,
/// sized to what this box can measure directly): per-depth round-cost
/// and tokens-committed EMAs feed a best tokens-per-cost choice, with
/// every depth probed once before exploiting and a slow re-probe
/// rotation keeping the estimates fresh as the context grows and the
/// cache tiers shift. Depth 0 — the plain greedy anchor round — is always
/// in the running, so speculation self-disables when the verify batch's
/// expert union stops paying for itself (the CPU-spilled MoE cost curve:
/// a T-token verify costs superlinearly more than one token).
struct SpecCtl {
    /// Round wall-milliseconds per depth (EMA; index = draft depth).
    cost: [f64; 5],
    /// Tokens committed per round at that depth (EMA).
    tok: [f64; 5],
    /// Rounds measured per depth.
    seen: [u32; 5],
    /// Rounds run.
    round: usize,
}

/// The cost EMA weight (fast: the tiers move with the context).
const SPEC_ALPHA_COST: f64 = 0.30;
/// The tokens-per-round EMA weight (slow: acceptance drifts).
const SPEC_ALPHA_TOK: f64 = 0.15;
/// Re-probe a rotating depth every this many rounds.
const SPEC_REPROBE: usize = 12;

impl SpecCtl {
    fn new() -> SpecCtl {
        SpecCtl { cost: [0.0; 5], tok: [0.0; 5], seen: [0; 5], round: 0 }
    }

    /// The depth the next round drafts (0 = the plain anchor round).
    fn next_k(&mut self, cap: usize) -> usize {
        self.round += 1;
        let cap = cap.min(4);
        // Unmeasured depths first (the shallow drafts that pay on spilled
        // experts probed before the deeper ones, plain last).
        for &d in &[1usize, 2, 3, 4, 0] {
            if d <= cap && self.seen[d] == 0 {
                return d;
            }
        }
        // A slow re-probe rotation keeps every depth's estimate warm.
        if self.round % SPEC_REPROBE == 0 {
            return (self.round / SPEC_REPROBE) % (cap + 1);
        }
        // Exploit: the best measured tokens-per-cost, ties to the
        // shallower depth.
        let mut best = 0usize;
        let mut best_rate = f64::INFINITY;
        for d in 0..=cap {
            if self.seen[d] == 0 {
                continue;
            }
            let rate = self.cost[d] / self.tok[d].max(1e-9);
            if rate < best_rate {
                best_rate = rate;
                best = d;
            }
        }
        best
    }

    /// Records one round at depth `k`: `ms` wall time, `tokens` committed.
    fn note(&mut self, k: usize, ms: f64, tokens: f64) {
        let k = k.min(4);
        if self.seen[k] == 0 {
            self.cost[k] = ms;
            self.tok[k] = tokens;
        } else {
            self.cost[k] += SPEC_ALPHA_COST * (ms - self.cost[k]);
            self.tok[k] += SPEC_ALPHA_TOK * (tokens - self.tok[k]);
        }
        self.seen[k] += 1;
    }
}

/// Deterministic sampling: greedy at `temperature <= 0`, else
/// temperature-softmax with top-k / top-p through the Philox stream.
fn sample(logits: &[f32], opts: &GenerateOptions, rng: &mut Philox) -> u32 {
    if opts.temperature <= 0.0 || logits.is_empty() {
        return argmax(logits);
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
