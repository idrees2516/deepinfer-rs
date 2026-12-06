//! # deepinfer-notebank
//!
//! **NoteBank** — the training-free sparse episodic memory for linear-attention
//! backbones (arXiv:2610.15715, "History Replays Itself: Unleashing Long
//! Context Capability in Linear Attention", KAUST): selected text spans are
//! archived **before future queries are known**, addressed with the backbone's
//! **native features**, and read back through the backbone's **native forward
//! computation via replay**. No external embedding model, no separately
//! trained retriever, no separate neural reader — the memory is plug-and-play
//! against a frozen checkpoint, and at the paper's 1M-token operating point it
//! raises Gated DeltaNet's six-task RULER mean from 1.7% to 70.3% while
//! adding ≤0.025% analytical FLOPs and ~1/2 600 of a matched MHA KV cache's
//! persistent storage.
//!
//! ## The three stages (§3.2, Alg. 1)
//!
//! * **Write — top-W per chunk** ([`write`]): the context is partitioned into
//!   consecutive `C`-token chunks (the recurrent state carried across
//!   boundaries — exactly the chunked-prefill calls the orchestrator makes).
//!   At each completed chunk the writer scores tokens by **native-key
//!   distinctiveness** `d_t = 1 − ⟨k̂_t, µ̂_chunk⟩` — the cosine against the
//!   chunk's normalised mean key direction, averaged over the indexed
//!   layer-head channels (Eq. 3; see [`features`] for the equation-form
//!   evidence) — selects the highest-summing `window_len`
//!   window over the region (the chunk extended with the last `tail_len`
//!   tokens of the preceding chunk, which keep their original-chunk scores),
//!   grows the sentence containing its central token with adjacent sentences
//!   up to the `B`-token budget, and repeats for `W = 2` on the non-excluded
//!   remainder. Each note stores the span's **original token IDs** and, per
//!   channel, the **compact query** (`dρ` fixed coordinates of the native
//!   query, BF16) at the channel's argmax-distinctiveness position (Eq. 4).
//! * **Address — top-R by voting** ([`address`]): the question is processed
//!   from a **copy** of the retained state `S_T` (the copy is discarded);
//!   every channel scores every note by the **maximum cosine** between its
//!   compact question queries and the note's address (Eq. 5) and votes for
//!   its argmax; the `R` most-voted notes win (ties prefer earlier-inserted),
//!   and their token IDs concatenate in document order.
//! * **Read — native replay** ([`NoteBank::answer`]): a fresh copy of `S_T`
//!   replays the retrieved text through the ordinary forward pass and then
//!   answers the question — `S_R = F(S_read, R)`, `Y ∼ p(·|S_R, Q)` (Eq. 6).
//!   An empty archive replays nothing.
//!
//! ## The backbone seam ([`backbone`])
//!
//! [`NoteBankBackbone`] is everything NoteBank needs from a frozen model:
//! a cloneable inference state, a state-advancing forward that can report
//! the per-channel native (key, query) features, and greedy generation.
//! [`GatedLinearBackbone`] is the in-tree reference — additive gated linear
//! attention, `S_t = a_t S_{t−1} + β_t v_t k_tᵀ` (Eq. 1) — which genuinely
//! forgets distant tokens, i.e. exhibits exactly the failure this memory
//! repairs, and doubles as the shape real GDN / Mamba-2 / hybrid checkpoints
//! slot into (for hybrid backbones, index only the recurrent blocks' channels
//! — the paper's Qwen3.5 case indexes its 24 GDN blocks, `J = 384`).
//!
//! ## Deterministic choices the paper leaves open (pinned here)
//!
//! 1. The highest-scoring **window** resolves ties to the earliest position.
//! 2. The **representative position** argmax (Eq. 4) resolves ties to the
//!    smallest position.
//! 3. A channel's **vote** (Eq. 5's argmax over notes) resolves ties to the
//!    smallest note index; the top-R vote count resolves ties to
//!    earlier-inserted notes (the paper states only the insertion preference).
//! 4. The window's **central token** is `window_len/2` (floor) into the window.
//! 5. Sentences are clamped to the candidate region (a note never spans
//!    tokens the writer lacks features for); the caller supplies the boundary
//!    set ([`SentenceBounds`]) because what ends a sentence is a
//!    tokenizer/model concern.
//! 6. With no boundaries the region is one sentence — App. B.2's own
//!    over-`B` fallback then makes notes contiguous `B`-token windows.
//! 7. A `W = 2` second note is built entirely **inside its candidate run**,
//!    which is what guarantees the paper's "two notes from a single write
//!    operation do not overlap".
//!
//! ## Not ported (and why)
//!
//! The optional **LoRA read adaptation** (App. B.4 — NB-LoRA) is a training
//! stage, not an inference mechanism; it is out of scope for this
//! inference-side crate. Mamba-2's **state rescaling** (`λ`) before readout
//! (App. C.3) is a backbone-side stabilization the trait's implementors own.
//! Both are documented at the trait.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod address;
pub mod backbone;
pub mod bank;
pub mod compact;
pub mod config;
pub mod features;
pub mod sentence;
pub mod write;

use address::{address_archive, QuestionFeatures, Retrieval};
use backbone::NoteBankBackbone;
use bank::NoteArchive;
use compact::CompactMap;
use config::NoteBankConfig;
use deepinfer_core::{ensure, Result};
use features::WriteFeatures;
use sentence::SentenceBounds;
use write::{region_toks, rolling_tail, write_notes, RegionTok};

/// The answer of one [`NoteBank::answer`] call: the chosen notes (insertion
/// order), the replay sequence (document order), and the generated tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// The archive indices of the retrieved notes, in insertion order.
    pub retrieved: Vec<usize>,
    /// The replay sequence `R` — the retrieved notes' token IDs in document
    /// order (empty when nothing was retrieved).
    pub replay: Vec<u32>,
    /// The generated tokens (greedy, stopped at `eos` or `max_new`).
    pub output: Vec<u32>,
}

/// The NoteBank pipeline over one backbone: ingest context (writing notes
/// question-independently), then answer questions by addressing and replay.
///
/// The retained state `S_T` is never mutated by [`NoteBank::answer`] — the
/// addressing pass runs on a discarded copy and the read pass on a fresh one
/// (Alg. 1) — so consecutive questions all branch from the same context
/// state, exactly the paper's problem setup.
pub struct NoteBank<B: NoteBankBackbone> {
    backbone: B,
    config: NoteBankConfig,
    compact: CompactMap,
    archive: NoteArchive,
    /// The retained inference state `S_T` (advanced over the processed
    /// context prefix only).
    state: B::State,
    /// The rolling tail of the last completed chunk (original-chunk features).
    tail: Vec<RegionTok>,
    /// Context tokens seen but not yet processed (fewer than `C` — the
    /// accumulating chunk).
    buffered: Vec<u32>,
    /// Total context tokens appended (the next context position).
    next_pos: u32,
    /// Context tokens forwarded into the state so far.
    processed: u32,
    /// The accumulated sentence-boundary set (absolute positions).
    bounds: SentenceBounds,
}

impl<B: NoteBankBackbone> NoteBank<B> {
    /// Builds the pipeline: validates the configuration and checks the
    /// backbone's geometry against it (the compact map is sampled once, from
    /// the configuration's seed, and stays fixed across documents and
    /// questions — App. B.3).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] when the backbone's channel count or
    /// query dimension disagrees with the configuration; propagates
    /// [`NoteBankConfig::validate`] and [`CompactMap::from_config`].
    pub fn new(backbone: B, config: NoteBankConfig) -> Result<NoteBank<B>> {
        config.validate()?;
        ensure!(
            backbone.channels() == config.channels,
            DimensionMismatch,
            "backbone reports {} channels, configuration says {}",
            backbone.channels(),
            config.channels
        );
        ensure!(
            backbone.query_dim() == config.query_dim,
            DimensionMismatch,
            "backbone reports query dim {}, configuration says {}",
            backbone.query_dim(),
            config.query_dim
        );
        let compact = CompactMap::from_config(&config)?;
        let archive = NoteArchive::new(&config);
        let state = backbone.init_state();
        Ok(NoteBank {
            backbone,
            config,
            compact,
            archive,
            state,
            tail: Vec::new(),
            buffered: Vec::new(),
            next_pos: 0,
            processed: 0,
            bounds: SentenceBounds::default(),
        })
    }

    /// The configuration in force.
    #[must_use]
    pub fn config(&self) -> &NoteBankConfig {
        &self.config
    }

    /// The archive built so far.
    #[must_use]
    pub fn archive(&self) -> &NoteArchive {
        &self.archive
    }

    /// The number of context tokens ingested so far.
    #[must_use]
    pub fn context_len(&self) -> usize {
        self.next_pos as usize
    }

    /// The persistent storage of the archive (Eq. 7 / App. C.7 — the
    /// GPU-resident address bank plus the CPU-resident IDs and metadata).
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.archive.storage_bytes(self.config.channels, self.config.address_dim)
    }

    /// Ingests more context: the tokens accumulate into `C`-token chunks,
    /// each completed chunk advancing the state, producing one write
    /// operation (up to `W` notes), and rolling its `tail_len`-token tail into
    /// the next one. A final incomplete chunk stays buffered — it is
    /// forwarded (without notes) by the next [`NoteBank::answer`] or completed
    /// by the next ingest.
    ///
    /// `sentence_breaks` are **absolute** context positions `p` meaning "a
    /// sentence ends after token `p`" (see [`SentenceBounds`]; an empty slice
    /// selects the contiguous degenerate mode — determinism choice 6). A
    /// boundary must not be reported ahead of the ingested tokens.
    ///
    /// # Errors
    /// Propagates the backbone's forward failures, the writer's archive
    /// capacity guard, and [`sentence::validate_bounds`].
    pub fn ingest(&mut self, tokens: &[u32], sentence_breaks: &[u32]) -> Result<()> {
        ensure!(
            sentence_breaks.iter().all(|&p| (p as usize) < self.next_pos as usize + tokens.len()),
            OutOfRange,
            "a sentence boundary lies ahead of the ingested context"
        );
        for &p in sentence_breaks {
            self.bounds.report(p);
        }
        self.buffered.extend_from_slice(tokens);
        self.next_pos += tokens.len() as u32;
        while self.buffered.len() >= self.config.chunk_size {
            let chunk: Vec<u32> = self.buffered.drain(..self.config.chunk_size).collect();
            let start = self.processed;
            let feats = self.backbone.forward_indexed(&mut self.state, &chunk)?;
            let wf = WriteFeatures::derive(&feats, &self.compact, self.config.channels, self.config.address_dim)?;
            let toks = region_toks(&wf, &chunk, start, self.config.channels, self.config.address_dim)?;
            let mut region = std::mem::take(&mut self.tail);
            region.extend(toks.iter().cloned());
            let insertion = self.archive.len() as u32;
            write_notes(&region, &self.bounds, &self.config, &mut self.archive, insertion)?;
            self.tail = rolling_tail(&toks, self.config.tail_len);
            self.processed += self.config.chunk_size as u32;
        }
        Ok(())
    }

    /// Answers a question: flushes any buffered context tokens into the
    /// state (no notes — the paper's final-incomplete-chunk rule; note this
    /// restarts the chunk grid for context ingested afterwards), then
    /// addresses the archive from a discarded state copy, replays the
    /// retrieved notes on a fresh copy, and generates.
    ///
    /// The retained state is not advanced past the context (answers are
    /// read-only over `S_T`).
    ///
    /// # Errors
    /// Propagates the backbone's forward/generate failures and the
    /// addressing stage's geometry checks.
    pub fn answer(&mut self, question: &[u32], max_new: usize, eos: u32) -> Result<Answer> {
        self.flush_partial()?;
        let retrieval = if !self.archive.is_empty() && self.config.retrieve_top_r > 0 {
            let mut s_retrieval = self.state.clone();
            let feats = self.backbone.forward_indexed(&mut s_retrieval, question)?;
            let qf = QuestionFeatures::from_native(&feats, &self.compact, &self.config)?;
            let retrieval = address_archive(&qf, &self.archive, &self.config)?;
            drop(s_retrieval); // Alg. 1 line 19: the temporary state is discarded.
            retrieval
        } else {
            Retrieval { note_indices: Vec::new(), replay: Vec::new() }
        };
        // Read (Eq. 6): a fresh copy replays, then answers.
        let mut s_read = self.state.clone();
        if !retrieval.replay.is_empty() {
            self.backbone.forward(&mut s_read, &retrieval.replay)?;
        }
        let output = self.backbone.generate(&mut s_read, question, max_new, eos)?;
        Ok(Answer { retrieved: retrieval.note_indices, replay: retrieval.replay, output })
    }

    /// Forwards the buffered partial chunk into the state (no write
    /// operation — App. B.2: "Any remaining tokens in a final incomplete
    /// chunk are processed by the backbone but produce no notes").
    fn flush_partial(&mut self) -> Result<()> {
        if self.buffered.is_empty() {
            return Ok(());
        }
        let partial = std::mem::take(&mut self.buffered);
        self.backbone.forward(&mut self.state, &partial)?;
        self.processed = self.next_pos;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use backbone::{BackboneConfig, GatedLinearBackbone};

    fn small_pipeline() -> NoteBank<GatedLinearBackbone> {
        let bb = GatedLinearBackbone::new(BackboneConfig::small()).unwrap();
        let cfg = NoteBankConfig {
            chunk_size: 16,
            write_budget: 2,
            note_limit: 8,
            window_len: 6,
            tail_len: 4,
            address_dim: 4,
            channels: 4,
            query_dim: 8,
            retrieve_top_r: 2,
            seed: 3,
            max_notes: 64,
        };
        NoteBank::new(bb, cfg).unwrap()
    }

    #[test]
    fn short_context_writes_no_notes_and_answers_from_the_state() {
        let mut nb = small_pipeline();
        nb.ingest(&[1, 2, 3, 4], &[]).unwrap();
        assert!(nb.archive().is_empty(), "a context shorter than C leaves the archive empty");
        let a = nb.answer(&[5], 4, 255).unwrap();
        assert!(a.retrieved.is_empty() && a.replay.is_empty());
        assert!(!a.output.is_empty());
    }

    #[test]
    fn geometry_mismatch_is_rejected_at_construction() {
        let bb = GatedLinearBackbone::new(BackboneConfig::small()).unwrap();
        let mut cfg = NoteBankConfig::gdn_default(4, 8);
        cfg.query_dim = 9; // BackboneConfig::small has d_k = 8.
        assert!(NoteBank::new(bb, cfg).is_err());
    }

    #[test]
    fn boundary_ahead_of_the_context_is_rejected() {
        let mut nb = small_pipeline();
        assert!(nb.ingest(&[1, 2], &[5]).is_err());
        assert!(nb.ingest(&[1, 2], &[1]).is_ok());
    }

    #[test]
    fn streaming_ingest_matches_one_shot_ingest() {
        let ctx: Vec<u32> = (0..64u32).map(|i| (i * 13) % 256).collect();
        let breaks: Vec<u32> = vec![7, 15, 23, 31, 39, 47, 55, 63];
        let mut a = small_pipeline();
        a.ingest(&ctx, &breaks).unwrap();
        let mut b = small_pipeline();
        for (lo, hi) in [(0usize, 20usize), (20, 40), (40, 64)] {
            let in_range: Vec<u32> =
                breaks.iter().copied().filter(|&p| (p as usize) >= lo && (p as usize) < hi).collect();
            b.ingest(&ctx[lo..hi], &in_range).unwrap();
        }
        assert_eq!(a.archive(), b.archive(), "streaming ingest is chunk-grid invariant");
        assert_eq!(a.context_len(), 64);
    }
}
