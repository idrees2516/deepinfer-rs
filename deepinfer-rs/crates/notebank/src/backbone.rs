//! The backbone seam and the reference gated linear-attention backbone
//! (Eq. 1).
//!
//! [`NoteBankBackbone`] is the plug-and-play interface the paper's Figure 2
//! assumes: a frozen pretrained model that can (a) advance a copyable
//! inference state over tokens while exposing its **native per-channel key
//! and query projections**, and (b) generate greedily from a state. The
//! replay readout is "the backbone's ordinary forward computation" — NoteBank
//! never sees weights, only features and tokens, which is what makes the
//! whole scheme training-free.
//!
//! [`GatedLinearBackbone`] is the in-tree reference consumer: the additive
//! gated linear attention of Eq. 1 with scalar decay (`A_t = a_t I` — the
//! additive/gated family of the paper's Preliminary section),
//!
//! ```text
//! S_t = a_t · S_{t−1} + β_t · v_t k_tᵀ,   o_t = S_t q_t,
//! ```
//!
//! one `(k, q, v)` projection per layer-head channel, Philox-deterministic
//! weights, greedy generation. It exists so the write → address → replay
//! pipeline is exercised end-to-end by a real recurrent update (a state that
//! genuinely forgets distant tokens — the failure mode NoteBank repairs),
//! and as the shape real GDN / Mamba-2 / hybrid checkpoints slot into.

use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Result};

use crate::features::ChunkFeatures;

/// The frozen-backbone interface NoteBank plugs into (Figure 2).
///
/// The state must be cheaply cloneable: the addressing stage runs on a
/// temporary copy of the retained state, and the read stage replays on a
/// fresh copy (Eq. 6) — two clones per question. Backbone-side conventions
/// the caller owns: position indices continue from the context boundary
/// during replay (never back to the notes' original positions — App. B.4),
/// and Mamba-2-class backbones may rescale their recurrent state before
/// readout (App. C.3's `λ`; not part of this trait).
pub trait NoteBankBackbone {
    /// The backbone's inference state (recurrent states + auxiliary caches).
    type State: Clone;

    /// The number of indexed layer-head channels `J` the backbone reports
    /// features for (the configuration must agree — checked at
    /// [`crate::NoteBank::new`]).
    fn channels(&self) -> usize;

    /// The native query dimension `dk` of every channel.
    fn query_dim(&self) -> usize;

    /// The initial inference state.
    fn init_state(&self) -> Self::State;

    /// Advances the state over `tokens` **and** reports the native
    /// per-channel key/query features of those tokens — the writer's and the
    /// addressing stage's view. Called on `C`-token context chunks during
    /// ingestion and on the question during addressing (from a state copy).
    fn forward_indexed(&self, state: &mut Self::State, tokens: &[u32]) -> Result<ChunkFeatures>;

    /// Advances the state over `tokens` without feature extraction — the
    /// replay/read path ("the backbone reads the retrieved text through its
    /// native forward computation", Eq. 6).
    fn forward(&self, state: &mut Self::State, tokens: &[u32]) -> Result<()>;

    /// Processes `question` and greedily decodes up to `max_new` tokens,
    /// stopping at `eos` (the paper's generation policy is greedy with
    /// task-specific limits). Returns the generated tokens (excludes the
    /// question).
    fn generate(&self, state: &mut Self::State, question: &[u32], max_new: usize, eos: u32) -> Result<Vec<u32>>;
}

/// The reference backbone's geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackboneConfig {
    /// Vocabulary size (token IDs are validated against it).
    pub vocab: usize,
    /// The embedding width `d_model`.
    pub d_model: usize,
    /// The number of layer-head channels `J = |L × H|` (every channel is an
    /// indexed addressing channel).
    pub channels: usize,
    /// The per-channel key/query dimension `dk`.
    pub d_k: usize,
    /// The per-channel value dimension `dv`.
    pub d_v: usize,
    /// The Philox seed for the deterministic weights.
    pub seed: u64,
}

impl BackboneConfig {
    /// A small default geometry for tests and examples.
    #[must_use]
    pub fn small() -> BackboneConfig {
        BackboneConfig { vocab: 256, d_model: 32, channels: 4, d_k: 8, d_v: 8, seed: 0x600D_5EED }
    }

    /// Validates the geometry.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on non-positive dimensions.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.vocab >= 1, OutOfRange, "vocab must be >= 1");
        ensure!(self.d_model >= 1, OutOfRange, "d_model must be >= 1");
        ensure!(self.channels >= 1, OutOfRange, "channels must be >= 1");
        ensure!(self.d_k >= 1, OutOfRange, "d_k must be >= 1");
        ensure!(self.d_v >= 1, OutOfRange, "d_v must be >= 1");
        Ok(())
    }
}

/// The reference backbone's Philox-deterministic weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceWeights {
    /// `[vocab][d_model]` — token embeddings (the only caller-mutable part:
    /// semantic clustering is a property of the trained model).
    pub embedding: Vec<Vec<f32>>,
    /// `[channels][d_k][d_model]` — per-channel key projections.
    pub w_k: Vec<Vec<Vec<f32>>>,
    /// `[channels][d_k][d_model]` — per-channel query projections.
    pub w_q: Vec<Vec<Vec<f32>>>,
    /// `[channels][d_v][d_model]` — per-channel value projections.
    pub w_v: Vec<Vec<Vec<f32>>>,
    /// `[channels][d_model]` — per-channel decay gates `a = σ(w_a · x)`.
    pub w_a: Vec<Vec<f32>>,
    /// `[channels][d_model]` — per-channel write gates `β = σ(w_b · x)`.
    pub w_b: Vec<Vec<f32>>,
    /// `[vocab][channels · d_v]` — the greedy readout head over the
    /// concatenated channel outputs.
    pub head: Vec<Vec<f32>>,
}

impl ReferenceWeights {
    /// Samples the weights from `Philox(seed, stream)` — small N(0, 1)
    /// entries; every stream is distinct per matrix so the draw is a pure
    /// function of `(config, seed)`.
    ///
    /// # Errors
    /// Propagates [`BackboneConfig::validate`].
    pub fn random(config: &BackboneConfig) -> Result<ReferenceWeights> {
        config.validate()?;
        let mut rng = Philox::new(config.seed, 0);
        let draw_mat = |rng: &mut Philox, rows: usize, cols: usize| -> Vec<Vec<f32>> {
            (0..rows)
                .map(|_| {
                    let v: Vec<f32> = (0..cols).map(|_| rng.normal_f32() * 0.1).collect();
                    v
                })
                .collect()
        };
        let draw_vec = |rng: &mut Philox, n: usize| -> Vec<f32> { (0..n).map(|_| rng.normal_f32() * 0.1).collect() };
        let embedding = draw_mat(&mut rng, config.vocab, config.d_model);
        let w_k = (0..config.channels)
            .map(|c| draw_mat(&mut Philox::new(config.seed, 100 + c as u64), config.d_k, config.d_model))
            .collect();
        let w_q = (0..config.channels)
            .map(|c| draw_mat(&mut Philox::new(config.seed, 200 + c as u64), config.d_k, config.d_model))
            .collect();
        let w_v = (0..config.channels)
            .map(|c| draw_mat(&mut Philox::new(config.seed, 300 + c as u64), config.d_v, config.d_model))
            .collect();
        let w_a = (0..config.channels)
            .map(|c| draw_vec(&mut Philox::new(config.seed, 400 + c as u64), config.d_model))
            .collect();
        let w_b = (0..config.channels)
            .map(|c| draw_vec(&mut Philox::new(config.seed, 500 + c as u64), config.d_model))
            .collect();
        let head = draw_mat(&mut rng, config.vocab, config.channels * config.d_v);
        Ok(ReferenceWeights { embedding, w_k, w_q, w_v, w_a, w_b, head })
    }
}

/// The reference state: one recurrent matrix per channel (Eq. 1's `S_t`) —
/// the fixed-size memory whose forgetting is exactly what NoteBank repairs.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceState {
    /// `[channels][d_v][d_k]` — the recurrent key-value state.
    pub s: Vec<Vec<Vec<f32>>>,
}

/// One token-step outputs: the per-channel native keys and queries (the
/// writer's / addressing stage's view) and the concatenated channel readout
/// (the greedy head's input).
type StepOut = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>);

/// The reference gated linear-attention backbone (Eq. 1, additive gated
/// form). See the module docs — it is the canonical consumer of the trait
/// and the end-to-end test vehicle.
#[derive(Debug, Clone)]
pub struct GatedLinearBackbone {
    config: BackboneConfig,
    weights: ReferenceWeights,
}

impl GatedLinearBackbone {
    /// A backbone with fresh deterministic weights.
    ///
    /// # Errors
    /// Propagates [`BackboneConfig::validate`].
    pub fn new(config: BackboneConfig) -> Result<GatedLinearBackbone> {
        let weights = ReferenceWeights::random(&config)?;
        Ok(GatedLinearBackbone { config, weights })
    }

    /// A backbone over caller-supplied weights (the checkpoint-loading seam —
    /// a real model brings trained tensors).
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on a geometry mismatch.
    pub fn from_weights(config: BackboneConfig, weights: ReferenceWeights) -> Result<GatedLinearBackbone> {
        ensure!(
            weights.embedding.len() == config.vocab,
            Checkpoint,
            "embedding rows {} != vocab {}",
            weights.embedding.len(),
            config.vocab
        );
        ensure!(
            weights.w_k.len() == config.channels && weights.w_q.len() == config.channels,
            Checkpoint,
            "channel mismatch in projections"
        );
        Ok(GatedLinearBackbone { config, weights })
    }

    /// The backbone's configuration.
    #[must_use]
    pub fn config(&self) -> &BackboneConfig {
        &self.config
    }

    /// The backbone's weights (for checkpoint-style mutation, e.g. crafting
    /// semantic clusters in tests).
    #[must_use]
    pub fn weights_mut(&mut self) -> &mut ReferenceWeights {
        &mut self.weights
    }

    fn mat_vec(w: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
        w.iter().map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum()).collect()
    }

    fn embed(&self, token: u32) -> Result<&[f32]> {
        ensure!(
            (token as usize) < self.config.vocab,
            OutOfRange,
            "token {token} outside the vocabulary ({})",
            self.config.vocab
        );
        Ok(&self.weights.embedding[token as usize])
    }

    /// One token's forward math: advances every channel's state, returns
    /// `(keys, queries)` per channel and the concatenated channel readout.
    fn step(&self, state: &mut ReferenceState, token: u32) -> Result<StepOut> {
        let x = self.embed(token)?.to_vec();
        let ch = self.config.channels;
        let (dk, dv) = (self.config.d_k, self.config.d_v);
        let mut keys = Vec::with_capacity(ch);
        let mut queries = Vec::with_capacity(ch);
        let mut out = Vec::with_capacity(ch * dv);
        for c in 0..ch {
            let k = Self::mat_vec(&self.weights.w_k[c], &x);
            let q = Self::mat_vec(&self.weights.w_q[c], &x);
            let v = Self::mat_vec(&self.weights.w_v[c], &x);
            // The scalar gates: a = σ(w_a·x), β = σ(w_b·x).
            let a: f32 =
                1.0 / (1.0 + (-self.weights.w_a[c].iter().zip(x.iter()).map(|(p, q)| p * q).sum::<f32>()).exp());
            let b: f32 =
                1.0 / (1.0 + (-self.weights.w_b[c].iter().zip(x.iter()).map(|(p, q)| p * q).sum::<f32>()).exp());
            // S_t = a·S_{t−1} + β·v kᵀ; o_t = S_t q.
            let s = &mut state.s[c];
            for i in 0..dv {
                for j in 0..dk {
                    let sij = a * s[i][j] + b * v[i] * k[j];
                    s[i][j] = sij;
                }
            }
            let o: Vec<f32> =
                s.iter().map(|row| row.iter().zip(q.iter()).map::<f32, _>(|(a, b)| a * b).sum()).collect();
            out.extend_from_slice(&o);
            keys.push(k);
            queries.push(q);
        }
        Ok((keys, queries, out))
    }

    /// The greedy argmax token (ties to the lowest id — the house sampler
    /// convention).
    fn argmax_vocab(&self, out: &[f32]) -> u32 {
        let mut best = 0u32;
        let mut best_score = f32::NEG_INFINITY;
        for (t, row) in self.weights.head.iter().enumerate() {
            let score: f32 = row.iter().zip(out.iter()).map(|(a, b)| a * b).sum();
            if score > best_score {
                best_score = score;
                best = t as u32;
            }
        }
        best
    }
}

impl NoteBankBackbone for GatedLinearBackbone {
    type State = ReferenceState;

    fn channels(&self) -> usize {
        self.config.channels
    }

    fn query_dim(&self) -> usize {
        self.config.d_k
    }

    fn init_state(&self) -> ReferenceState {
        ReferenceState { s: vec![vec![vec![0.0; self.config.d_k]; self.config.d_v]; self.config.channels] }
    }

    fn forward_indexed(&self, state: &mut ReferenceState, tokens: &[u32]) -> Result<ChunkFeatures> {
        ensure!(
            state.s.len() == self.config.channels && state.s[0].len() == self.config.d_v,
            Internal,
            "state geometry mismatch"
        );
        let ch = self.config.channels;
        let dk = self.config.d_k;
        let mut feats = ChunkFeatures {
            keys: vec![Vec::new(); ch],
            queries: vec![Vec::new(); ch],
            tokens: tokens.len(),
            query_dim: dk,
        };
        for &t in tokens {
            let (keys, queries, _out) = self.step(state, t)?;
            for c in 0..ch {
                feats.keys[c].extend_from_slice(&keys[c]);
                feats.queries[c].extend_from_slice(&queries[c]);
            }
        }
        feats.validate(ch)?;
        Ok(feats)
    }

    fn forward(&self, state: &mut ReferenceState, tokens: &[u32]) -> Result<()> {
        ensure!(
            state.s.len() == self.config.channels && state.s[0].len() == self.config.d_v,
            Internal,
            "state geometry mismatch"
        );
        for &t in tokens {
            self.step(state, t)?;
        }
        Ok(())
    }

    fn generate(&self, state: &mut ReferenceState, question: &[u32], max_new: usize, eos: u32) -> Result<Vec<u32>> {
        ensure!(
            state.s.len() == self.config.channels && state.s[0].len() == self.config.d_v,
            Internal,
            "state geometry mismatch"
        );
        // The question's last position predicts the first answer token
        // (the trait contract C.6's accounting assumes).
        let mut last_out: Option<Vec<f32>> = None;
        for &t in question {
            let (_, _, o) = self.step(state, t)?;
            last_out = Some(o);
        }
        let Some(mut o) = last_out else {
            // An empty question leaves no readout — nothing to decode from.
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let next = self.argmax_vocab(&o);
            if next == eos {
                break;
            }
            out.push(next);
            let (_, _, o2) = self.step(state, next)?;
            o = o2;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::Error;

    #[test]
    fn incremental_and_chunked_states_agree_bit_exactly() {
        let bb = GatedLinearBackbone::new(BackboneConfig::small()).unwrap();
        let mut a = bb.init_state();
        let mut b = bb.init_state();
        let tokens: Vec<u32> = (0..40).map(|i| (i * 7) % 256).collect();
        for &t in &tokens {
            bb.step(&mut a, t).unwrap();
        }
        bb.forward(&mut b, &tokens).unwrap();
        assert_eq!(a, b, "chunked forward must equal token-by-token recurrence");
    }

    #[test]
    fn state_copy_is_isolated() {
        let bb = GatedLinearBackbone::new(BackboneConfig::small()).unwrap();
        let mut s1 = bb.init_state();
        let mut copy = s1.clone();
        bb.forward(&mut s1, &[1, 2, 3]).unwrap();
        assert_ne!(s1, copy, "the original advanced");
        let s_before = copy.clone();
        bb.forward(&mut copy, &[9, 9, 9]).unwrap();
        assert_ne!(copy, s_before, "the copy advanced");
        assert_ne!(s1, copy);
    }

    #[test]
    fn out_of_vocab_tokens_are_rejected() {
        let bb = GatedLinearBackbone::new(BackboneConfig::small()).unwrap();
        let mut s = bb.init_state();
        assert!(matches!(bb.forward(&mut s, &[256]), Err(Error::OutOfRange(_))));
    }
}
