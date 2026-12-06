//! End-to-end NoteBank tests through the reference gated linear-attention
//! backbone (arXiv:2610.15715).
//!
//! The `GatedLinearBackbone` here plays the paper's role of a *pretrained*
//! linear-attention model: its recurrent state genuinely forgets (the
//! paper's failure mode — a fixed-size state asked to preserve an
//! ever-growing history), and its embedding carries the "semantics" — the
//! tests craft a two-cluster embedding (a Philox-drawn pair of orthogonal
//! base directions: filler text in one cluster, the needle and the question
//! in the other) exactly the way a trained model's key/query geometry
//! separates rare informative tokens from filler. Everything else — writing,
//! addressing, voting, replay, generation — runs the production pipeline.
//!
//! What is *not* claimed: the reference backbone has no real language
//! training, so "the answer contains the value" is not asserted; what is
//! asserted is the paper's actual mechanism — the needle's evidence is
//! archived, addressed by the question's native features, voted to the top,
//! and replayed right before the question (Alg. 1's full control flow).

use deepinfer_core::rng::Philox;
use deepinfer_notebank::backbone::{BackboneConfig, GatedLinearBackbone};
use deepinfer_notebank::config::NoteBankConfig;
use deepinfer_notebank::{Answer, NoteBank};

/// The crafted two-cluster vocabulary (filler vs. needle/question).
struct Clusters {
    /// Filler tokens (cluster B — the haystack), `0..248`.
    filler: std::ops::Range<u32>,
    /// Needle tokens (cluster A — the evidence), `248..256`.
    needle: std::ops::Range<u32>,
    /// Question tokens (also cluster A), `256..264`.
    question: std::ops::Range<u32>,
}

/// A crafted backbone: two orthogonal embedding clusters (`α` for
/// needle/question tokens, `β` for filler, each with 2% noise), everything
/// else deterministic-random. The needle tokens' keys are then
/// near-orthogonal to the filler-dominated chunk-mean direction — exactly
/// what Eq. 3's distinctiveness and Eq. 5's late interaction need (the
/// paper's Fig. 5a: rare evidence is what gets archived).
fn crafted_backbone(seed: u64) -> (GatedLinearBackbone, Clusters) {
    let clusters = Clusters { filler: 0..248, needle: 248..256, question: 256..264 };
    let mut bb =
        GatedLinearBackbone::new(BackboneConfig { vocab: 264, d_model: 32, channels: 4, d_k: 8, d_v: 8, seed })
            .unwrap();
    let d = 32;
    let mut rng = Philox::new(9, 0);
    // Two orthogonal unit base directions.
    let mut alpha: Vec<f32> = (0..d).map(|_| rng.normal_f32()).collect();
    let mut norm: f32 = alpha.iter().map(|x| x * x).sum::<f32>().sqrt();
    for a in &mut alpha {
        *a /= norm;
    }
    let mut beta: Vec<f32> = (0..d).map(|_| rng.normal_f32()).collect();
    let dot: f32 = beta.iter().zip(alpha.iter()).map(|(b, a)| b * a).sum();
    for (b, a) in beta.iter_mut().zip(alpha.iter()) {
        *b -= dot * a;
    }
    norm = beta.iter().map(|x| x * x).sum::<f32>().sqrt();
    for b in &mut beta {
        *b /= norm;
    }
    let w = bb.weights_mut();
    for tok in 0..264u32 {
        let in_alpha = clusters.needle.contains(&tok) || clusters.question.contains(&tok);
        let base = if in_alpha { &alpha } else { &beta };
        for j in 0..d {
            w.embedding[tok as usize][j] = base[j] + 0.02 * rng.normal_f32();
        }
    }
    (bb, clusters)
}

/// Filler context of `len` tokens with a 4-token needle at `needle_at`
/// (sentence-aligned) and a sentence break every `sentence` tokens.
fn haystack(len: usize, needle_at: usize, sentence: usize, clusters: &Clusters) -> (Vec<u32>, Vec<u32>) {
    let mut tokens = Vec::with_capacity(len);
    let mut breaks = Vec::new();
    let mut filler = clusters.filler.start;
    for pos in 0..len {
        if pos >= needle_at && pos < needle_at + 4 {
            tokens.push(clusters.needle.start + (pos - needle_at) as u32);
        } else {
            tokens.push(filler);
            filler += 1;
            if filler >= clusters.filler.end {
                filler = clusters.filler.start;
            }
        }
        if (pos + 1) % sentence == 0 {
            breaks.push(pos as u32);
        }
    }
    (tokens, breaks)
}

/// The small-geometry configuration (C = 32, W = 2, B = 16, window 12, tail
/// 8, dρ = 4, R = 2).
fn small_cfg() -> NoteBankConfig {
    NoteBankConfig {
        chunk_size: 32,
        write_budget: 2,
        note_limit: 16,
        window_len: 12,
        tail_len: 8,
        address_dim: 4,
        channels: 4,
        query_dim: 8,
        retrieve_top_r: 2,
        seed: 77,
        max_notes: 64,
    }
}

/// A small-geometry pipeline plus its clusters.
fn small_pipeline(seed: u64) -> (NoteBank<GatedLinearBackbone>, Clusters) {
    let (bb, clusters) = crafted_backbone(seed);
    (NoteBank::new(bb, small_cfg()).unwrap(), clusters)
}

/// A pipeline over a crafted backbone with caller-supplied configuration.
fn pipeline_with(seed: u64, cfg: NoteBankConfig) -> (NoteBank<GatedLinearBackbone>, Clusters) {
    let (bb, clusters) = crafted_backbone(seed);
    (NoteBank::new(bb, cfg).unwrap(), clusters)
}

/// Does the retrieved set include a note containing needle tokens?
fn retrieved_needle(nb: &NoteBank<GatedLinearBackbone>, answer: &Answer, clusters: &Clusters) -> bool {
    answer.retrieved.iter().any(|&i| nb.archive().notes()[i].token_ids.iter().any(|t| clusters.needle.contains(t)))
}

#[test]
fn the_needle_is_archived_addressed_voted_and_replayed() {
    let (mut nb, clusters) = small_pipeline(5);
    // 320 tokens (10 chunks), needle at 160 (inside chunk 5), sentences of 8.
    let (ctx, breaks) = haystack(320, 160, 8, &clusters);
    nb.ingest(&ctx, &breaks).unwrap();
    assert_eq!(nb.context_len(), 320);
    // At most W = 2 notes per chunk; every note within the B = 16 budget.
    assert!(!nb.archive().is_empty());
    assert!(nb.archive().len() <= 20, "at most W per chunk (got {})", nb.archive().len());
    for note in nb.archive().notes() {
        assert!(note.len() <= 16, "note budget violated: {}", note.len());
    }
    // The needle was archived: some note contains the needle tokens.
    let needle_note = nb
        .archive()
        .notes()
        .iter()
        .find(|n| n.token_ids.iter().any(|t| clusters.needle.contains(t)))
        .expect("the needle sentence must be archived (Eq. 3 distinctive keys win the window)");
    assert!(
        needle_note.start >= 128 && needle_note.start < 200,
        "the needle note sits at the needle position (start {})",
        needle_note.start
    );
    // Ask with cluster-A tokens: the needle note must be voted to the top
    // and its tokens replayed (Alg. 1's address + read).
    let question = vec![clusters.question.start, clusters.question.start + 1, clusters.question.start + 2];
    let answer = nb.answer(&question, 8, 263).unwrap();
    assert!(!answer.retrieved.is_empty());
    assert!(
        retrieved_needle(&nb, &answer, &clusters),
        "the needle note must be retrieved (got {:?})",
        answer.retrieved
    );
    assert!(
        answer.replay.iter().any(|t| clusters.needle.contains(t)),
        "the replay sequence must contain the needle tokens (got {:?})",
        answer.replay
    );
    // Storage accounting is live (Eq. 7).
    assert_eq!(nb.storage_bytes(), nb.archive().storage_bytes(4, 4));
    assert!(nb.storage_bytes() > 0);
    // The answer ran greedily and produced tokens.
    assert!(!answer.output.is_empty());
}

#[test]
fn the_needle_is_found_at_the_paper_geometry_4k() {
    // App. C.3's geometry: C = 512, W = 2, B = 64, window 48, tail 32 — at a
    // 4 096-token context (8 chunks); needle at 1 600 (inside chunk 3).
    let cfg = NoteBankConfig {
        chunk_size: 512,
        write_budget: 2,
        note_limit: 64,
        window_len: 48,
        tail_len: 32,
        address_dim: 4,
        channels: 4,
        query_dim: 8,
        retrieve_top_r: 2,
        seed: 77,
        max_notes: 64,
    };
    let (mut nb, clusters) = pipeline_with(11, cfg);
    let (ctx, breaks) = haystack(4096, 1600, 16, &clusters);
    nb.ingest(&ctx, &breaks).unwrap();
    assert_eq!(nb.archive().len(), 16, "8 chunks × W = 2");
    assert!(
        nb.archive().notes().iter().any(|n| n.token_ids.iter().any(|t| clusters.needle.contains(t))),
        "the needle is archived at 4K"
    );
    let question = vec![clusters.question.start, clusters.question.start + 1];
    let answer = nb.answer(&question, 8, 263).unwrap();
    assert!(
        retrieved_needle(&nb, &answer, &clusters),
        "the needle note must be retrieved at the paper geometry (notes {:?})",
        answer.retrieved
    );
    assert!(answer.replay.iter().any(|t| clusters.needle.contains(t)));
}

#[test]
fn answers_are_bit_deterministic_and_repeatable() {
    let (mut a, clusters) = small_pipeline(21);
    let (mut b, _) = small_pipeline(21); // Same seeds → same backbone, same map.
    let (ctx, breaks) = haystack(192, 96, 8, &clusters);
    a.ingest(&ctx, &breaks).unwrap();
    b.ingest(&ctx, &breaks).unwrap();
    assert_eq!(a.archive(), b.archive(), "two pipelines over the same inputs build identical archives");
    let question = vec![clusters.question.start + 1];
    let a1 = a.answer(&question, 8, 263).unwrap();
    let b1 = b.answer(&question, 8, 263).unwrap();
    assert_eq!(a1, b1, "identical pipelines answer identically");
    // The retained state is untouched by answers: answering again repeats.
    let a2 = a.answer(&question, 8, 263).unwrap();
    assert_eq!(a1, a2, "answer() branches from the same S_T twice");
    assert_eq!(a.archive(), b.archive(), "answering does not touch the archive");
    assert_eq!(a.context_len(), 192);
}

#[test]
fn different_questions_branch_from_the_same_state() {
    let (mut nb, clusters) = small_pipeline(31);
    let (ctx, breaks) = haystack(192, 32, 8, &clusters);
    nb.ingest(&ctx, &breaks).unwrap();
    let archive_before = nb.archive().clone();
    // A cluster-A question retrieves the needle; a filler question votes
    // filler notes (both branch from the same retained state).
    let q_needle = vec![clusters.question.start];
    let q_filler = vec![clusters.filler.start, clusters.filler.start + 1];
    let a1 = nb.answer(&q_needle, 4, 263).unwrap();
    let a2 = nb.answer(&q_filler, 4, 263).unwrap();
    assert_eq!(nb.archive(), &archive_before, "answers never mutate the archive");
    assert!(a1.replay.iter().any(|t| clusters.needle.contains(t)), "the needle question replays needle evidence");
    assert!(!a2.replay.iter().any(|t| clusters.needle.contains(t)), "the filler question does not");
    assert_ne!(a1.replay, a2.replay);
}

#[test]
fn empty_question_and_disabled_replay_are_no_ops() {
    let cfg = NoteBankConfig { retrieve_top_r: 0, ..small_cfg() };
    let (mut nb, clusters) = pipeline_with(41, cfg);
    let (ctx, breaks) = haystack(96, 48, 8, &clusters);
    nb.ingest(&ctx, &breaks).unwrap();
    assert!(!nb.archive().is_empty());
    // R = 0: the archive exists, nothing is ever replayed.
    let a = nb.answer(&[clusters.question.start], 4, 263).unwrap();
    assert!(a.retrieved.is_empty() && a.replay.is_empty());
    assert!(!a.output.is_empty());
    // An empty question leaves no readout — the reference backbone decodes
    // nothing, and retrieval has no query features to vote with.
    let b = nb.answer(&[], 4, 263).unwrap();
    assert!(b.replay.is_empty() && b.output.is_empty());
}

#[test]
fn streaming_ingest_answers_identically() {
    let (mut a, clusters) = small_pipeline(51);
    let (mut b, _) = small_pipeline(51);
    let (ctx, breaks) = haystack(256, 128, 8, &clusters);
    a.ingest(&ctx, &breaks).unwrap();
    // The same context in three uneven pieces (crossing the 32-token chunk
    // grid many times): the writer's grid is over the whole context, so the
    // archive and answers must be identical.
    for (lo, hi) in [(0usize, 70usize), (70, 200), (200, 256)] {
        let in_range: Vec<u32> = breaks.iter().copied().filter(|p| (*p as usize) >= lo && (*p as usize) < hi).collect();
        b.ingest(&ctx[lo..hi], &in_range).unwrap();
    }
    assert_eq!(a.archive(), b.archive(), "the write grid is over the whole context, not the ingest calls");
    let question = vec![clusters.question.start, clusters.question.start + 2];
    assert_eq!(a.answer(&question, 8, 263).unwrap(), b.answer(&question, 8, 263).unwrap());
}
