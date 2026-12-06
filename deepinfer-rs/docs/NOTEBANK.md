# The NoteBank lane — episodic memory for linear attention, training-free

> The port of **NoteBank** (arXiv:2610.15715, "History Replays Itself:
> Unleashing Long Context Capability in Linear Attention" — KAUST,
> Schmidhuber et al.): a sparse episodic memory that archives selected
> text **before future queries are known**, addresses it with the
> backbone's **native features**, and reads it back through the
> backbone's **native forward computation via replay** — training-free,
> plug-and-play, no external embedding model, no trained retriever, no
> separate reader. Crate: `deepinfer-notebank`.

## Why this landed (the research verdict of Dec 6 2026)

The session's brief surveyed four candidate sources; the verdict, and
what each contributes:

| Source | What it is | Verdict |
|---|---|---|
| **NoteBank** (arXiv:2610.15715) | Training-free episodic memory for recurrent backbones: GDN's six-task RULER mean at 1M tokens **1.7% → 70.3%**, at ≤0.025% added analytical FLOPs and ~1/2 600 of a matched MHA KV cache's persistent storage | **Implemented** — the only one that is (a) pure algorithm (no kernels, no training, no checkpoints), (b) a fit for our deterministic reference contract, (c) aimed at the exact backbone class our long-context lanes serve (GDN / Mamba-2 / the GDN blocks of Qwen3.5-class hybrids — the Strata `qwen35moe` family) |
| PHOTON (ACL 2026 long-1778 + `Chiytako/photon-experiment`) | Hierarchical autoregressive architecture (bottom-up chunker encoders, recursive top-down decoders, HierGen/RecGen) needing from-scratch training; the repo is a GB10-scale from-scratch reimplementation (47M–204M params, 200M–1.5B tokens) with no real checkpoint ecosystem | Not now — an inference engine for models that don't exist publicly; revisit when a real PHOTON checkpoint ships. The repo's own v2 README is the honest reference for what the architecture actually buys (chunk-parallel decoding at an architectural perplexity cost) |
| vLLM PR #60339 (suffix decoding, MRV2) | GPU n-gram speculator: per-request suffix match + 1M-token cross-request GPU token ring with a hash index (11–35 µs vs 1.3–4.5 ms suffix-tree), frequency voting, adaptive per-slot verification; 1.39× offline / 1.44× online at concurrency 1 on Qwen2.5-7B | Not now — built on vLLM's MRV2 CUDA-graph / async-scheduling machinery; our spec-decode lane is MTP/DFly2 (already in `deepinfer-mtp`). The **hash-index corpus** technique is the transferable idea, tracked as a follow-up for our drafter |
| (arXiv 2612.05921 — carried from the earlier brief) | — | Dropped from this pass |

## The mechanism, as ported (§3.2, Alg. 1, App. B.2/B.3)

**Write — top-W per chunk.** The context is partitioned into consecutive
`C`-token chunks (exactly the chunked-prefill calls the orchestrator
makes — the recurrent state carries across boundaries). At each
completed chunk, tokens are scored by **native-key distinctiveness**
(Eq. 3, with Eq. 8's chunk mean):

```
d_t^{l,h} = 1 − ⟨k̂_t^{l,h}, µ̂^{l,h}_chunk⟩        d_t = (1/J)·Σ_{(l,h)} d_t^{l,h}
```

— `1 − cos(key, chunk-mean-of-unit-keys)`: mean-aligned (typical) keys
score ≈ 0, orthogonal (rare, informative) keys score ≈ 1. The
highest-summing `window_len` window over the candidate region (the chunk
extended with the last `tail_len` tokens of the *preceding* chunk, which
keep their original-chunk scores) seeds the note; the sentence containing
its central token grows with whole adjacent sentences (left first, then
right) up to the `B`-token budget; for `W = 2` the sentences overlapping
the first note are excluded and the best window over the remaining runs
seeds the second note — the two notes of one write never overlap. Each
note stores the span's **original token IDs** and, per layer-head
channel, the **compact query** at the channel's argmax-distinctiveness
position (Eq. 4): `dρ` fixed coordinates of the native query, selected
by a per-channel Philox-sampled coordinate map that is identical across
documents and questions, stored BF16 unnormalised (App. B.3).

**> Equation-form note.** Plain-text PDF extraction renders Eq. 3
ambiguously (‖·‖ vs ⟨·,·⟩). A character-level read of the typeset
glyphs pins it to the **inner product** `1 − ⟨k̂, µ̂⟩`: Eq. 3 uses the
same `⟨·,·⟩` delimiters as Eq. 5's cosine (`⟨û, ρ̂⟩` — the ColBERT
late interaction the running text names), with the operand comma
between them and no minus sign between the operands. It is also the
only reading under which "distinctiveness" and the paper's high
archived-gold coverage (Fig. 5a) are coherent.

**Address — top-R by voting.** The question is processed from a **copy**
of the retained state `S_T` (the copy is discarded after retrieval);
each channel scores every note by the **maximum cosine** between its
compact question queries and the note's address (Eq. 5, match-time
protocol: BF16 → FP32 → ℓ2 → dot) and votes for its argmax (Eq. 5's
indicator `V`). The `R` most-voted notes win (vote ties prefer
earlier-inserted notes); their token IDs concatenate in document order
into the replay sequence. Empty archive (or `R = 0`): zero replay.

**Read — native replay.** A fresh copy of `S_T` replays the retrieved
text through the ordinary forward pass and then answers:
`S_R = F(S_read, R)`, `Y ∼ p(·|S_R, Q)` (Eq. 6). Position indices
continue from the context boundary (App. B.4); an optional Mamba-2-class
state rescaling `λ` before readout is a backbone-side knob (App. C.3),
documented at the trait, not part of this crate.

## The seam (`NoteBankBackbone`)

Everything NoteBank needs from a frozen model: a cloneable inference
state (two clones per question — the retrieval copy and the read
copy), a state-advancing forward that reports per-channel native
(key, query) features, greedy generation, and the channel/query-dim
geometry (validated at construction). `GatedLinearBackbone` is the
in-tree reference — additive gated linear attention, `S_t = a_t S_{t−1}
+ β_t v_t k_tᵀ` (Eq. 1) — which genuinely forgets distant tokens (the
failure mode NoteBank repairs) and doubles as the shape real GDN /
Mamba-2 / hybrid checkpoints slot into. Hybrid backbones index only
their recurrent blocks' channels (the paper's Qwen3.5 case: 24 GDN
blocks, `J = 384`).

## Configuration (App. C.3, pinned)

| Knob | GDN / GDN-2 | Mamba-2 | Where |
|---|---|---|---|
| Chunk `C` | 512 | 256 | `NoteBankConfig::gdn_default` / `::mamba2_default` |
| Write budget `W` | 2 | 2 | |
| Note limit `B` | 64 | 64 | |
| Salience window | 48 | 48 | |
| Rolling tail | 32 | 32 | |
| Address dim `dρ` | 16 | 16 | |
| Retrieval `R` | 1 / 2 / 4 | 1 / 2 / 4 | |
| Channels `J` | 192 (24×8) | 48 | backbone-derived |

Storage (Eq. 7 / App. C.7): `N_T ≤ W·⌊T/C⌋` notes; the address bank is
`N_T · J · dρ · 2` bytes (BF16) and the host side `Σ|z_i|·4 + 8·N_T`
— at the paper's 1M-token GDN point ≈ 24 MiB against a matched full-MHA
KV cache's 192 GiB (≈ 1/2 600). `NoteArchive::storage_bytes` /
`NoteBank::storage_bytes` compute it live; `max_notes` (default 65 536)
is the DoS guard.

## Deterministic choices the paper leaves open (pinned in the crate)

1. The highest-scoring **window** resolves ties to the earliest position.
2. The **representative position** argmax (Eq. 4) resolves ties to the
   smallest position.
3. A channel's **vote** resolves argmax ties to the smallest note index;
   the top-R count resolves ties to earlier-inserted notes (the paper
   states only the insertion preference).
4. The window's **central token** is `window_len/2` (floor) into it.
5. Sentences are clamped to the candidate region; the caller supplies
   the boundary set (`SentenceBounds` — what ends a sentence is a
   tokenizer/model concern). No boundaries ⇒ one sentence per region ⇒
   App. B.2's own over-`B` fallback makes notes contiguous windows.
6. The `W = 2` second note is built entirely inside its candidate run
   (this is what makes the paper's "two notes of one write do not
   overlap" invariant hold).
7. Chunk-grid semantics under streaming ingest: the writer's grid is
   over the **whole** context; a final incomplete chunk is forwarded by
   the next `answer` (no notes — App. B.2) which restarts the grid for
   any later-ingested context.

## Not ported (and why)

* **NB-LoRA** (App. B.4) — a training stage (LoRA on the read stage,
  <9.3M tokens), not an inference mechanism; out of scope for an
  inference-side crate.
* **Mamba-2 state rescaling** (`λ`) — backbone-side stabilization, owned
  by the trait implementor.
* The **routing alternatives** of §6.2 (BM25, BGE, mean-pooled
  embeddings) — the paper's default native routing is the shipped one;
  the seam (`address_archive` taking pre-built `QuestionFeatures`) is
  where an alternative router plugs in.

## Validation

47 tests (`cargo test -p deepinfer-notebank`): hand-computed
distinctiveness/cosine cases (including the equation-form probe above),
coordinate-map distinctness and determinism, sentence segmentation /
expansion budgets / the long-sentence fallback, the two-note
non-overlap invariant, Eq. 7 storage accounting against the paper's
numbers, vote tallies with tie-breaks, document-order replay, and the
end-to-end needle-in-haystack through the reference backbone — the
needle is archived, voted to the top and replayed at both the small
geometry and the paper's exact operating geometry (C = 512, W = 2,
B = 64, window 48, tail 32) at 4K context — plus bit-determinism
(repeat `answer()`s identical), archive immutability under answers,
streaming-vs-one-shot-ingest equality, and the empty-question / `R = 0`
no-ops.

## Follow-ups

* A GDN checkpoint lane: `GatedLinearBackbone` is the shape; a real
  GDN / GDN-2 / Mamba-2 forward (FLA-style) slots behind the same trait.
* The Strata `qwen35moe` native-execution lane (see `STRATA.md`) is the
  natural first real consumer — its GDN blocks are the indexed channels.
* An alternative router behind the `QuestionFeatures` seam (§6.2 shows
  BM25 gains Mamba-2's RULER 37.6 → 52.7 at 87 ms vs 26 ms — the
  trade-off is the point).
* GPU batched matching: `O(|Q|·N_T·J·dρ)` is embarrassingly parallel
  (the paper's routing is 26 ms at 1M tokens on an H100); our CPU
  reference pins the semantics only.
