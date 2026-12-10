//! The Qwen4 model: the layer loop (PLE → hc mix → mixer → hc combine →
//! hc mix → MoE → hc combine, per layer), the final hc head mixer that
//! replaces the output norm, and the per-sequence state (GDN states, QSA
//! caches, the PLE history, the token log).
//!
//! One forward processes a chunk of `T` tokens; `T == 1` is the decode
//! path (every projection a quantized GEMV through the tier), larger
//! chunks are prefill (dequant + parallel GEMM). The residual state is
//! `hc` streams of `n_embd`; the embedding seeds every stream with the
//! same row.

use deepinfer_core::{ensure, Error, Result};

use crate::config::{LayerKind, Qwen4Config};
use crate::gdn::{forward_chunk as gdn_forward, GdnScratch, GdnState, GdnWeights};
use crate::hc::{HcScratch, HcWeights};
use crate::moe::{forward_chunk as moe_forward, MoeScratch, MoeWeights};
use crate::ple::{forward_chunk as ple_forward, PleScratch, PleState, PleWeights};
use crate::qsa::{forward_chunk as qsa_forward, QsaCache, QsaScratch, QsaWeights};
use crate::rope::ImRope;
use crate::tensors::TensorMap;
use crate::tier::{Region, WeightTier};
/// One layer's resolved weights.
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// The pre-attention hc mixer.
    pub hc_attn: HcWeights,
    /// The pre-FFN hc mixer.
    pub hc_ffn: HcWeights,
    /// The GDN weights (recurrent layers).
    pub gdn: Option<GdnWeights>,
    /// The QSA weights (full-attention layers).
    pub qsa: Option<QsaWeights>,
    /// The MoE weights (every layer).
    pub moe: MoeWeights,
}

/// The per-sequence state.
pub struct SeqState {
    /// The token log (all positions, current chunk included once a
    /// forward has run over it).
    pub tokens: Vec<u32>,
    /// GDN states, indexed by the model's gdn slot table.
    pub gdn: Vec<GdnState>,
    /// QSA caches, indexed by the model's qsa slot table.
    pub qsa: Vec<QsaCache>,
    /// The PLE conv history.
    pub ple: Option<PleState>,
}

impl SeqState {
    /// The number of tokens processed (the next absolute position).
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no tokens have been processed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Reusable forward scratch (one per engine).
#[derive(Default)]
pub struct ModelScratch {
    hc: HcScratch,
    gdn: GdnScratch,
    qsa: QsaScratch,
    moe: MoeScratch,
    ple: PleScratch,
    res: Vec<f32>,
    mixed: Vec<f32>,
    inject: Vec<f32>,
    block: Vec<f32>,
    head: Vec<f32>,
}

/// The model: config, tier, resolved weights, the rope and the layer/slot
/// tables.
pub struct Qwen4Model {
    /// The configuration.
    pub cfg: Qwen4Config,
    /// The out-of-core weight tier.
    pub tier: WeightTier,
    /// Per-layer weights.
    pub layers: Vec<LayerWeights>,
    /// `layers[il]`'s GDN state slot (or none).
    pub gdn_slot: Vec<Option<usize>>,
    /// `layers[il]`'s QSA cache slot (or none).
    pub qsa_slot: Vec<Option<usize>>,
    /// The PLE module weights (its layer points into `layers`).
    pub ple: Option<PleWeights>,
    /// The lm head (pinned at load).
    pub lm_head: Region,
    /// The final hc mixer (`output_hc_norm` / `hc_head_down` / `hc_head_up`).
    pub head_mix: HcWeights,
    /// The token embedding region.
    pub embed: Region,
    /// The rope.
    pub rope: ImRope,
    /// The LAMQ MoE per layer (a packed model; empty on GGUF loads).
    pub lamq_moe: Vec<std::sync::Arc<crate::lamq::loader::LamqMoe>>,
}

/// Reads a small tensor as f32 through the tier (norms, biases, tables).
pub(crate) fn dequant_f32(tier: &WeightTier, span: &crate::tensors::TensorSpan) -> Result<Vec<f32>> {
    let r = Region::from_span(span)?;
    let mut out = vec![0.0f32; r.out_len * r.in_len];
    tier.dequant_region(&r, &mut out)?;
    Ok(out)
}

impl Qwen4Model {
    /// Loads the model: opens the shards, parses the config, resolves every
    /// tensor, dequantizes the small ones and pins the lm head.
    ///
    /// # Errors
    /// Every loader error names the missing tensor or the bad shape;
    /// [`Error::Io`] on shard open failures.
    pub fn load(map: &TensorMap, mut cfg: Qwen4Config, tier: WeightTier, pin_head: bool) -> Result<Qwen4Model> {
        ensure!(!map.shards.is_empty(), InvalidArgument, "no shards to load");
        let d = cfg.n_embd;
        let name = |p: &str, il: usize| format!("blk.{il}.{p}");
        let span = |p: &str| map.span(p);
        let opt = |p: &str| map.opt_span(p);

        // The model-level pieces. The vocabulary width comes from the head
        // when the metadata omits it (Qwen4 GGUFs do).
        let embed = Region::from_span(span("token_embd.weight")?)?;
        let head_span = map
            .opt_span("output.weight")
            .ok_or_else(|| Error::invalid("no tensor \"output.weight\" in the model directory"))?;
        if cfg.vocab == 0 {
            cfg.vocab = head_span.out_len() as usize;
        }
        let lm_head = Region::from_span(head_span)?;
        let head_mix = HcWeights {
            gamma: dequant_f32(&tier, span("output_hc_norm.weight")?)?,
            down_inject: None,
            down: Some(Region::from_span(span("output_hc_down.weight")?)?),
            inject: None,
            up: Region::from_span(span("output_hc_up.weight")?)?,
            hc: cfg.hc,
            n_embd: d,
            hc_lr: cfg.hc_lr,
        };
        head_mix.validate()?;

        // The PLE module, when the model has one.
        let mut ple = None;
        if let Some(p) = &cfg.ple {
            let il = p.layer;
            let n = |x: &str| name(x, il);
            let norm = |x: &str| -> Result<Vec<f32>> {
                dequant_f32(&tier, span(&n(x))?).map_err(|e| Error::invalid(format!("ple {x}: {e}")))
            };
            let table_scale = match opt("per_layer_token_embd.scale").map(Region::from_span) {
                Some(Ok(r)) => {
                    let b = tier.read_small(&r, 4)?;
                    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                }
                Some(Err(e)) => return Err(e),
                None => None,
            };
            let conv1d_span = span(&n("ple_conv1d.weight"))?;
            ple = Some(PleWeights {
                key: Region::from_span(span(&n("ple_key.weight"))?)?,
                value: Region::from_span(span(&n("ple_value.weight"))?)?,
                norm_key: norm("ple_norm_key.weight")?,
                norm_query: norm("ple_norm_query.weight")?,
                norm_conv: norm("ple_norm_conv.weight")?,
                conv1d: dequant_f32(&tier, conv1d_span)?,
                table: Region::from_span(span("per_layer_token_embd.weight")?)?,
                table_scale,
            });
        }

        // The layers.
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut gdn_slot = Vec::with_capacity(cfg.n_layer);
        let mut qsa_slot = Vec::with_capacity(cfg.n_layer);
        let mut gdn_n = 0usize;
        let mut qsa_n = 0usize;
        for il in 0..cfg.n_layer {
            let layer_kind = cfg.layers[il];
            let gamma = |x: &str| {
                dequant_f32(&tier, span(&name(x, il))?).map_err(|e| Error::invalid(format!("layer {il} {x}: {e}")))
            };
            let hc = |which: &str| -> Result<HcWeights> {
                let w = HcWeights {
                    gamma: gamma(&format!("hc_{which}_norm.weight"))?,
                    down_inject: opt(&name(&format!("hc_{which}_down_inject.weight"), il))
                        .map(Region::from_span)
                        .transpose()?,
                    down: opt(&name(&format!("hc_{which}_down.weight"), il)).map(Region::from_span).transpose()?,
                    inject: opt(&name(&format!("hc_{which}_inject.weight"), il)).map(Region::from_span).transpose()?,
                    up: Region::from_span(span(&name(&format!("hc_{which}_up.weight"), il))?)?,
                    hc: cfg.hc,
                    n_embd: d,
                    hc_lr: cfg.hc_lr,
                };
                w.validate()?;
                Ok(w)
            };
            let mut gdn = None;
            let mut qsa = None;
            match layer_kind {
                LayerKind::Recurrent => {
                    let w = GdnWeights {
                        qkv_gate: opt(&name("attn_qkv_gate.weight", il)).map(Region::from_span).transpose()?,
                        qkv: opt(&name("attn_qkv.weight", il)).map(Region::from_span).transpose()?,
                        gate: opt(&name("attn_gate.weight", il)).map(Region::from_span).transpose()?,
                        beta_alpha: opt(&name("ssm_beta_alpha.weight", il)).map(Region::from_span).transpose()?,
                        beta: opt(&name("ssm_beta.weight", il)).map(Region::from_span).transpose()?,
                        alpha: opt(&name("ssm_alpha.weight", il)).map(Region::from_span).transpose()?,
                        dt: dequant_f32(&tier, span(&name("ssm_dt.bias", il))?)?,
                        a: dequant_f32(&tier, span(&name("ssm_a", il))?)?,
                        conv1d: dequant_f32(&tier, span(&name("ssm_conv1d.weight", il))?)?,
                        norm: dequant_f32(&tier, span(&name("ssm_norm.weight", il))?)?,
                        out: Region::from_span(span(&name("ssm_out.weight", il))?)?,
                    };
                    w.validate(&cfg)?;
                    gdn = Some(w);
                }
                LayerKind::Full => {
                    let w = QsaWeights {
                        wq: Region::from_span(span(&name("attn_q.weight", il))?)?,
                        wk: Region::from_span(span(&name("attn_k.weight", il))?)?,
                        wv: Region::from_span(span(&name("attn_v.weight", il))?)?,
                        wo: Region::from_span(span(&name("attn_output.weight", il))?)?,
                        q_norm: dequant_f32(&tier, span(&name("attn_q_norm.weight", il))?)?,
                        k_norm: dequant_f32(&tier, span(&name("attn_k_norm.weight", il))?)?,
                        idx_q: Region::from_span(span(&name("indexer.q_proj.weight", il))?)?,
                        idx_k: Region::from_span(span(&name("indexer.k_proj.weight", il))?)?,
                        idx_q_norm: dequant_f32(&tier, span(&name("indexer.q_norm.weight", il))?)?,
                        idx_k_norm: dequant_f32(&tier, span(&name("indexer.k_norm.weight", il))?)?,
                    };
                    qsa = Some(w);
                }
            }
            let moe = MoeWeights {
                router: Region::from_span(span(&name("ffn_gate_inp.weight", il))?)?,
                gate_exps: opt(&name("ffn_gate_exps.weight", il)).map(Region::from_span).transpose()?,
                up_exps: opt(&name("ffn_up_exps.weight", il)).map(Region::from_span).transpose()?,
                gate_up_exps: opt(&name("ffn_gate_up_exps.weight", il)).map(Region::from_span).transpose()?,
                down_exps: Region::from_span(span(&name("ffn_down_exps.weight", il))?)?,
                shexp_router: Region::from_span(span(&name("ffn_gate_inp_shexp.weight", il))?)?,
                sh_gate: Region::from_span(span(&name("ffn_gate_shexp.weight", il))?)?,
                sh_up: Region::from_span(span(&name("ffn_up_shexp.weight", il))?)?,
                sh_down: Region::from_span(span(&name("ffn_down_shexp.weight", il))?)?,
            };
            moe.validate(&cfg)?;
            gdn_slot.push(gdn.as_ref().map(|_| {
                let s = gdn_n;
                gdn_n += 1;
                s
            }));
            qsa_slot.push(qsa.as_ref().map(|_| {
                let s = qsa_n;
                qsa_n += 1;
                s
            }));
            layers.push(LayerWeights { hc_attn: hc("attn")?, hc_ffn: hc("ffn")?, gdn, qsa, moe });
        }

        let rope = ImRope::new(cfg.rope_theta, cfg.rope_sections, cfg.n_rot)?;
        if pin_head {
            tier.pin(&lm_head)?;
        }
        Ok(Qwen4Model { cfg, tier, layers, gdn_slot, qsa_slot, ple, lm_head, head_mix, embed, rope, lamq_moe: Vec::new() })
    }

    /// Warms the next layer's dense weights (the sweep is deterministic —
    /// layer `il + 1`'s pages stream in while `il` computes). The experts
    /// are streamed by the MoE stage itself (their choice is data-dependent).
    pub fn prefetch_layer(&self, il: usize) {
        let Some(lw) = self.layers.get(il) else { return };
        let p = &lw.hc_attn;
        if let Some(di) = &p.down_inject {
            self.tier.prefetch(di, 0, di.out_len);
        }
        if let Some(d) = &p.down {
            self.tier.prefetch(d, 0, d.out_len);
        }
        self.tier.prefetch(&p.up, 0, p.up.out_len);
        let f = &lw.hc_ffn;
        if let Some(di) = &f.down_inject {
            self.tier.prefetch(di, 0, di.out_len);
        }
        if let Some(d) = &f.down {
            self.tier.prefetch(d, 0, d.out_len);
        }
        self.tier.prefetch(&f.up, 0, f.up.out_len);
        if let Some(g) = &lw.gdn {
            if let Some(q) = &g.qkv_gate {
                self.tier.prefetch(q, 0, q.out_len);
            }
            self.tier.prefetch(&g.out, 0, g.out.out_len);
        }
        if let Some(q) = &lw.qsa {
            self.tier.prefetch(&q.wq, 0, q.wq.out_len);
            self.tier.prefetch(&q.wk, 0, q.wk.out_len);
            self.tier.prefetch(&q.wv, 0, q.wv.out_len);
            self.tier.prefetch(&q.wo, 0, q.wo.out_len);
            self.tier.prefetch(&q.idx_q, 0, q.idx_q.out_len);
            self.tier.prefetch(&q.idx_k, 0, q.idx_k.out_len);
        }
        let m = &lw.moe;
        self.tier.prefetch(&m.router, 0, m.router.out_len);
        self.tier.prefetch(&m.sh_gate, 0, m.sh_gate.out_len);
        self.tier.prefetch(&m.sh_up, 0, m.sh_up.out_len);
        self.tier.prefetch(&m.sh_down, 0, m.sh_down.out_len);
    }

    /// Warms the next token's data-dependent reads: the embedding row and
    /// the PLE n-gram table rows (both known the moment the token is sampled).
    pub fn prefetch_token_paths(&self, st: &SeqState, token: u32) {
        let n_prev = self.cfg.ple.as_ref().map_or(0, |p| p.ngram - 1);
        let skip = st.tokens.len().saturating_sub(n_prev);
        let tail = &st.tokens[skip..];
        self.prefetch_paths(tail, token);
    }

    /// The explicit-prev form: warms the embedding row and the PLE rows for
    /// `token` against a caller-supplied tail (the speculative path drafts
    /// tokens that are not in the sequence log yet). `prev_tail` ends at
    /// the token right before `token`; the hash wants the n-1 previous
    /// tokens newest-first.
    pub fn prefetch_paths(&self, prev_tail: &[u32], token: u32) {
        self.tier.prefetch(&self.embed, token as usize, 1);
        if let (Some(p), Some(pw)) = (self.cfg.ple.as_ref(), self.ple.as_ref()) {
            let eos = p.eos;
            let n_prev = p.ngram - 1;
            let prev: Vec<Option<u32>> = (1..=n_prev)
                .map(|back| prev_tail.len().checked_sub(back).and_then(|i| prev_tail.get(i)).copied())
                .collect();
            let rows = crate::ple::hash_rows(p, token, &prev, eos);
            for r in rows {
                self.tier.prefetch(&pw.table, r as usize, 1);
            }
        }
    }

    /// Allocates a fresh sequence state for `cap` context positions.
    #[must_use]
    pub fn new_state(&self, cap: usize) -> SeqState {
        let n_gdn = self.gdn_slot.iter().filter(|s| s.is_some()).count();
        let n_qsa = self.qsa_slot.iter().filter(|s| s.is_some()).count();
        SeqState {
            tokens: Vec::with_capacity(cap),
            gdn: (0..n_gdn).map(|_| GdnState::new(&self.cfg)).collect(),
            qsa: (0..n_qsa).map(|_| QsaCache::new(&self.cfg, cap)).collect(),
            ple: self.ple.is_some().then(|| PleState::new(&self.cfg)),
        }
    }

    /// Runs one chunk (`new_tokens` appended to the sequence) and returns
    /// the **last** token's logits (`[vocab]`).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] / [`Error::CapacityExceeded`] when the
    /// context overflows; tier errors.
    pub fn forward(&self, st: &mut SeqState, new_tokens: &[u32], sc: &mut ModelScratch) -> Result<Vec<f32>> {
        let out = self.forward_ex(st, new_tokens, sc, LogitsMode::Last)?;
        Ok(out.logits_last)
    }

    /// The extended forward: how many positions' logits to compute, and
    /// the final wide residuals (the MTP anchors) always captured.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward`].
    pub fn forward_ex(
        &self,
        st: &mut SeqState,
        new_tokens: &[u32],
        sc: &mut ModelScratch,
        mode: LogitsMode,
    ) -> Result<ForwardOut> {
        self.forward_inner(st, new_tokens, sc, mode)
    }

    /// The implementation (kept private so the doc entry stays on the
    /// public wrappers).
    fn forward_inner(
        &self,
        st: &mut SeqState,
        new_tokens: &[u32],
        sc: &mut ModelScratch,
        mode: LogitsMode,
    ) -> Result<ForwardOut> {
        ensure!(!new_tokens.is_empty(), InvalidArgument, "a forward needs at least one token");
        let t_count = new_tokens.len();
        let pos_start = st.tokens.len();
        let pos_end = pos_start + t_count;
        let cap = st.qsa.first().map(|c| c.k.len() / (self.cfg.n_kv_head * self.cfg.head_dim)).unwrap_or(pos_end);
        ensure!(pos_end <= cap, CapacityExceeded, "positions [{pos_start}, {pos_end}) exceed the context window {cap}");
        st.tokens.extend_from_slice(new_tokens);

        let d = self.cfg.n_embd;
        let hcd = self.cfg.hc * d;
        // 1. The embedding seeds every stream with the same row.
        sc.res.clear();
        sc.res.resize(t_count * hcd, 0.0);
        let mut rows: Vec<u64> = Vec::with_capacity(t_count);
        for t in new_tokens {
            rows.push(u64::from(*t));
        }
        let mut emb = vec![0.0f32; t_count * d];
        self.tier.gather_rows(&self.embed, &rows, &mut emb)?;
        for t in 0..t_count {
            for c in 0..self.cfg.hc {
                sc.res[t * hcd + c * d..t * hcd + (c + 1) * d].copy_from_slice(&emb[t * d..(t + 1) * d]);
            }
        }

        // 2. The layers.
        for il in 0..self.cfg.n_layer {
            if il + 1 < self.cfg.n_layer {
                self.prefetch_layer(il + 1);
            }
            let lw = &self.layers[il];
            // The PLE module runs before this layer's attention mix.
            if let (Some(pw), Some(pcfg), Some(ps)) = (&self.ple, self.cfg.ple.as_ref(), st.ple.as_mut()) {
                if pcfg.layer == il {
                    ple_forward(&self.tier, pw, &self.cfg, pcfg, ps, &mut sc.ple, &mut sc.res, &st.tokens, pos_start)?;
                }
            }
            // Attn mix → mixer → combine.
            sc.mixed.clear();
            sc.mixed.resize(t_count * d, 0.0);
            sc.inject.clear();
            sc.inject.resize(t_count * self.cfg.hc, 0.0);
            lw.hc_attn.mix_chunk(&self.tier, &sc.res, self.cfg.rms_eps, &mut sc.mixed, &mut sc.inject, &mut sc.hc)?;
            sc.block.clear();
            sc.block.resize(t_count * d, 0.0);
            match (&lw.gdn, &lw.qsa) {
                (Some(g), None) => {
                    let slot = self.gdn_slot[il].expect("gdn slot");
                    let gs = &mut st.gdn[slot];
                    gdn_forward(&self.tier, g, &self.cfg, gs, &mut sc.gdn, &sc.mixed, &mut sc.block)?;
                }
                (None, Some(q)) => {
                    let slot = self.qsa_slot[il].expect("qsa slot");
                    let qc = &mut st.qsa[slot];
                    qsa_forward(
                        &self.tier,
                        q,
                        &self.cfg,
                        qc,
                        &self.rope,
                        &mut sc.qsa,
                        &sc.mixed,
                        pos_start,
                        &mut sc.block,
                    )?;
                }
                _ => return Err(Error::invalid(format!("layer {il} has no mixer"))),
            }
            for t in 0..t_count {
                HcWeights::combine(
                    &mut sc.res[t * hcd..(t + 1) * hcd],
                    &sc.block[t * d..(t + 1) * d],
                    &sc.inject[t * self.cfg.hc..(t + 1) * self.cfg.hc],
                );
            }
            // FFN mix → MoE → combine.
            lw.hc_ffn.mix_chunk(&self.tier, &sc.res, self.cfg.rms_eps, &mut sc.mixed, &mut sc.inject, &mut sc.hc)?;
            sc.block.fill(0.0);
            if let Some(m) = self.lamq_moe.get(il) {
                crate::lamq::moe::forward_chunk(&self.tier, m, &self.cfg, &mut sc.moe, &sc.mixed, &mut sc.block)?;
            } else {
                moe_forward(&self.tier, &lw.moe, &self.cfg, &mut sc.moe, &sc.mixed, &mut sc.block)?;
            }
            for t in 0..t_count {
                HcWeights::combine(
                    &mut sc.res[t * hcd..(t + 1) * hcd],
                    &sc.block[t * d..(t + 1) * d],
                    &sc.inject[t * self.cfg.hc..(t + 1) * self.cfg.hc],
                );
            }
        }

        // 3. The final wide residuals of every position — the MTP anchor
        //    rows (h_nextn).
        let h_all = sc.res[..t_count * hcd].to_vec();
        let mut logits_all = Vec::new();
        let mut logits_last = Vec::new();
        let positions: Vec<usize> = match mode {
            LogitsMode::None => Vec::new(),
            LogitsMode::Last => vec![t_count - 1],
            LogitsMode::All => (0..t_count).collect(),
        };
        for p in positions {
            let last = &sc.res[p * hcd..(p + 1) * hcd];
            sc.head.clear();
            sc.head.resize(d, 0.0);
            let mut inj = vec![0.0f32; self.cfg.hc];
            self.head_mix.mix_chunk(&self.tier, last, self.cfg.rms_eps, &mut sc.head, &mut inj, &mut sc.hc)?;
            let mut logits = vec![0.0f32; self.cfg.vocab];
            self.tier.gemv_par(&self.lm_head, &sc.head, &mut logits)?;
            if p + 1 == t_count {
                logits_last = logits.clone();
            }
            logits_all.push(logits);
        }
        Ok(ForwardOut { logits_last, logits_all, h_all })
    }
}

/// How many positions of a chunk get their logits computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    /// None — the state-only pass (the speculative replay).
    None,
    /// Only the last position (plain decode).
    Last,
    /// Every position (the speculative verify batch).
    All,
}

/// The extended forward's result.
#[derive(Debug, Default, Clone)]
pub struct ForwardOut {
    /// The last position's logits (empty in [`LogitsMode::None`]).
    pub logits_last: Vec<f32>,
    /// Per-position logits, ascending (empty unless [`LogitsMode::All`]).
    pub logits_all: Vec<Vec<f32>>,
    /// Every position's final wide residual `[T][hc * n_embd]` — the MTP
    /// pairing rows `h_nextn`.
    pub h_all: Vec<f32>,
}
