//! The MSA2 Index-Branch **training objective** — the KL distillation with the cross-head shared-LSE regularizer (§3.2.2 Eq. 9–12), its window-level form over the compressed index keys (§3.4.2 Eq. 18), the Softmax-Pool backward (Eq. 17 gradients into the member keys and the probe `q̂`), the calibration-mean initializer `q̂ = 𝔼[q^I]` (Appendix E Eq. 41), and the full projection backward (RoPE-conjugate → RMSNorm backward → weight outer products — the reference form of the §4.2.3 fused kernel).
//!
//! ## Why this module exists
//!
//! The serving lane ([`crate::select_blocks`], [`crate::serve`]) scores blocks with the **exp-free Max-Max** reduction over raw logits (Eq. 8). That reduction is only correct because training keeps the `H_I` index heads' raw logits *comparable*: softmax-normalized ranking is invariant to a per-head offset, so a plain per-head distillation loss leaves the per-head LSE normalizers `L_h` unconstrained and a drifting head can hijack the cross-head maximum. The paper fixes this by regularizing the head-level masses toward uniform — which collapses the whole objective into ONE KL with a **shared** normalizer `L̄` (§3.2.2 "Implementation via shared LSE").
//!
//! ## The objective
//!
//! Teacher (`p_{h,j}`, detached): the group-averaged Main-Branch attention over the selected set `S` — the `H_q` query heads are partitioned into `H_I` contiguous groups `H_h` of `H_q/H_I` heads and `p_{h,j} = (1/|H_h|) Σ_{ℓ∈H_h} softmax_j(q_ℓ·k_j/√d_h)` (Eq. 9; the source is [`crate::selected_attention_probs`]).
//!
//! Student: the raw index logits `s_{h,j} = ⟨q^I_h, k_j⟩/√d_I` with the **shared** normalizer
//!
//! `L_h = LSE_j(s_{h,·})`, `L̄ = log((1/H_I) Σ_r exp(L_r))`, `p̃_{h,j} = exp(s_{h,j} − L̄)` (the effective student — Eq. 12's `H_I·π_h·p̂_{h,j}` identity, `π_h = exp(L_h)/Σ_r exp(L_r)` being the head mass).
//!
//! `L_KL = (1/H_I) Σ_h Σ_{j∈S} p_{h,j} · log(p_{h,j} / p̃_{h,j})` — exactly `L_distill + L_head` (Eq. 12) in one evaluation.
//!
//! **Gradient** (the analytic form the §4.2.3 fused kernel implements): `∂L_KL/∂s_{h,j} = (p̃_{h,j} − p_{h,j}) / H_I` — the student-minus-teacher residual, derived from the two-term form via `∂L̄/∂s_{h,j} = π_h·p̂_{h,j}` and `Σ_{j∈S} p_{h,j} = 1`.
//!
//! ## The window-level (compressed) form (§3.4.2 Eq. 18)
//!
//! With `4×` index-key compression the student's items are the **windows** `W_g ⊆ S` (the local block is EXCLUDED from `S` — pooling a window inside the query's own block can mix the current token with future ones): the teacher pools AFTER softmax (`P_{h,g} = Σ_{j∈W_g} p_{h,j}`) while the student pools keys BEFORE softmax (`s̄_{h,g} = ⟨q^I_h, k̄_g⟩/√d_I` over the pooled keys `k̄_g`, Eq. 17) and applies the same shared-LSE softmax over the surviving windows. The gradient has the same residual form `∂L/∂s̄_{h,g} = (p̃_{h,g} − P_{h,g})/H_I`; the §4.2.3 kernel then "within each four-token compression window, reduces score gradients and feeds them straight into the gradient matrix multiplications".
//!
//! ## Softmax-Pool backward (Eq. 17)
//!
//! With `k̄_g = Σ_j w_j k_j` and `w = softmax_j(⟨q̂, k_j⟩/√d_I)`, given the pooled-key gradient `∂L/∂k̄_g` (accumulated over the `H_I` heads):
//!
//! * `∂L/∂k_j = w_j · ∂L/∂k̄_g + (∂L/∂z_j) · q̂/√d_I` with `z_j = ⟨q̂, k_j⟩/√d_I` and `∂L/∂z_j = w_j · ⟨∂L/∂k̄_g, k_j − k̄_g⟩` — the direct path plus the softmax-weight path;
//! * `∂L/∂q̂ = Σ_j (∂L/∂z_j) · k_j / √d_I`.
//!
//! ## Projection backward (the full key/query chain)
//!
//! [`PoolBackward::dk`] and [`IndexerKl::d_query_rows`] are w.r.t. the **rotated, RMSNormed** index rows ([`crate::index_key_rows`] / [`crate::index_query_rows`] output). [`projection_backward`] walks the chain back to the weight matrices: the RoPE **conjugate** (transpose) rotation ([`deepinfer_core::rope::Rope::apply_conjugate_at`]), the no-gain RMSNorm backward `dy = (dz − z·⟨dz,z⟩/n)/s`, and the outer products `∂L/∂W = Σ dy ⊗ x`.
//!
//! ## Determinism contract
//!
//! Fixed iteration orders everywhere (heads ascending, items ascending, window members ascending); the LSE normalizers use the max-shifted form in a single ascending pass; all state is derived per call. Identical inputs produce bit-identical losses and gradients.

use crate::config::Msa2Config;
use crate::indexer::IndexKeyState;
use crate::project_xwt;
use crate::NORM_EPS;
use deepinfer_core::rope::Rope;
use deepinfer_core::{ensure, Result};

/// The shared-LSE KL in one evaluation: the loss, its gradient w.r.t. the student items (logits), and the telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct KlTerm {
    /// `L_KL = L_distill + L_head` (nats).
    pub loss: f32,
    /// `∂L/∂s_{h,t}` — row-major `[H_I][items]`: the residual `(p̃ − p)/H_I`.
    pub dlogits: Vec<f32>,
    /// The effective student `p̃_{h,t}` (row-major `[H_I][items]`) — softmax over items with the SHARED normalizer `L̄`.
    pub student: Vec<f32>,
    /// The teacher distribution (row-major `[H_I][items]`).
    pub teacher: Vec<f32>,
    /// The head masses `π_h` (row-major `[H_I]`) — uniform at the optimum of the regularizer.
    pub head_masses: Vec<f32>,
    /// The per-head LSE normalizers `L_h` (row-major `[H_I]`).
    pub head_lse: Vec<f32>,
}

/// Computes the shared-LSE KL term from a teacher distribution and the raw student logits (§3.2.2 Eq. 12, the collapsed `L_distill + L_head` form).
///
/// `teacher` and `logits` are row-major `[H_I][items]`; each teacher row must sum to 1 (the caller normalizes over its own `S`).
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::InvalidArgument`] on empty items; [`deepinfer_core::Error::Numerical`] on non-finite inputs.
pub fn shared_lse_kl(teacher: &[f32], logits: &[f32], h_i: usize, items: usize) -> Result<KlTerm> {
    ensure!(h_i >= 1, InvalidArgument, "h_i must be >= 1");
    ensure!(items >= 1, InvalidArgument, "items must be >= 1");
    let total = h_i * items;
    ensure!(
        teacher.len() == total,
        DimensionMismatch,
        "teacher has {} elements, expected h_i*items = {total}",
        teacher.len()
    );
    ensure!(
        logits.len() == total,
        DimensionMismatch,
        "logits has {} elements, expected h_i*items = {total}",
        logits.len()
    );
    for (i, &v) in teacher.iter().enumerate() {
        ensure!(v.is_finite(), Numerical, "teacher[{i}] is not finite ({v})");
    }
    for (i, &v) in logits.iter().enumerate() {
        ensure!(v.is_finite(), Numerical, "logits[{i}] is not finite ({v})");
    }

    // Per-head LSE (max-shifted, members ascending — the deterministic
    // pinned form).
    let mut head_lse = vec![0.0f32; h_i];
    for h in 0..h_i {
        let row = &logits[h * items..(h + 1) * items];
        head_lse[h] = lse(row);
    }
    // The shared normalizer L̄ = log((1/H_I) Σ_r exp(L_r)).
    let lbar = lse(&head_lse) - (h_i as f32).ln();
    // Head masses π_h = exp(L_h) / Σ_r exp(L_r).
    let head_masses = softmax(&head_lse);

    // Loss and gradient: p̃ = exp(s − L̄); the p·log p part of the
    // loss has no student gradient, and the residual form gives
    // dL/ds = (p̃ − p)/H_I.
    let mut student = vec![0.0f32; total];
    let mut dlogits = vec![0.0f32; total];
    let mut loss = 0.0f32;
    for h in 0..h_i {
        for t in 0..items {
            let i = h * items + t;
            let p = teacher[i];
            let pt = (logits[i] - lbar).exp();
            student[i] = pt;
            if p > 0.0 {
                loss += p * (p.ln() - (logits[i] - lbar)) / h_i as f32;
            }
            dlogits[i] = (pt - p) / h_i as f32;
        }
    }
    Ok(KlTerm { loss, dlogits, student, teacher: teacher.to_vec(), head_masses, head_lse })
}

/// Max-shifted LSE over `x` in ascending order (the deterministic pinned form).
fn lse(x: &[f32]) -> f32 {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut acc = 0.0f32;
    for &v in x {
        acc += (v - m).exp();
    }
    m + acc.ln()
}

/// Plain softmax over `x` (max-shifted, ascending order).
fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut acc = 0.0f32;
    for &v in x {
        acc += (v - m).exp();
    }
    x.iter().map(|&v| (v - m).exp() / acc).collect()
}

/// One loss window: the state's window index and the span-relative member positions (the teacher pooling sums the member probabilities — Eq. 18's `P_{h,g}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LossWindow {
    /// The window's index in [`IndexKeyState::windows`].
    pub window: usize,
    /// Span-relative member positions, ascending (`first..end` in the teacher-probs span).
    pub members: std::ops::Range<usize>,
}

/// Partitions a teacher-probs span into the loss windows (§3.4.2: `W_g ⊆ S`, the local block EXCLUDED): every window whose members all lie inside the causal span of a selected block, except the query's own block's windows.
///
/// `span_of_block` is the causal row range (span-relative) of each selected block, ascending, from the same walk [`crate::selected_attention_probs`] uses. A window that straddles a block boundary (possible only in the misaligned `W ∤ B_k` layout) is conservatively excluded — in the paper's aligned `W = 4 | B_k = 16` layout windows never straddle.
pub fn loss_windows(
    cfg: &Msa2Config,
    state: &IndexKeyState,
    selection: &[i32],
    position: u32,
    span_of_block: &[(u32, std::ops::Range<usize>)],
) -> Vec<LossWindow> {
    let own_block = position as usize / cfg.block_size;
    let mut selected: Vec<u32> = selection.iter().filter(|&&b| b >= 0).map(|&b| b as u32).collect();
    selected.sort_unstable();
    selected.dedup();
    let mut out = Vec::new();
    // Walk the state's windows in ascending order; a window joins the
    // loss iff its block is selected, is not the local block, and all
    // its member rows lie inside that block's causal span.
    for (wi, win) in state.windows().iter().enumerate() {
        let block = (win.start / cfg.block_size) as u32;
        if block == own_block as u32 {
            continue; // the local block is excluded (Eq. 18's S)
        }
        let Some((_, span)) = span_of_block.iter().find(|(b, _)| *b == block) else {
            continue; // not selected
        };
        // Span-relative member positions: rows are span-contiguous per
        // selected block (the causal slices walk), so member row r
        // maps to span.start + (r − block*B).
        let block_start_row = block as usize * cfg.block_size;
        let first = span.start + (win.start - block_start_row);
        let end = first + win.members;
        if win.start + win.members <= block_start_row + cfg.block_size && end <= span.end && win.members >= 1 {
            out.push(LossWindow { window: wi, members: first..end });
        }
    }
    out
}

/// The window-level KL term (§3.4.2 Eq. 18): teacher pooled AFTER softmax (`P_{h,g} = Σ_{j∈W_g} p_{h,j}`), student over the compressed-window logits `s̄_{h,g}` with the shared-LSE softmax.
///
/// `teacher_token` is the group-averaged teacher over the span (`[H_I][span]`, from [`group_average`]); `windows` partitions a subset of the span; `pooled_logits` is `[H_I][n_windows]`.
///
/// # Errors
/// Propagates [`shared_lse_kl`]; [`deepinfer_core::Error::DimensionMismatch`] when the logits disagree with the window count.
pub fn window_level_kl(
    teacher_token: &[f32],
    span: usize,
    windows: &[LossWindow],
    pooled_logits: &[f32],
    h_i: usize,
) -> Result<KlTerm> {
    ensure!(
        teacher_token.len() == h_i * span,
        DimensionMismatch,
        "teacher_token has {} elements, expected h_i*span = {}",
        teacher_token.len(),
        h_i * span
    );
    ensure!(
        pooled_logits.len() == h_i * windows.len(),
        DimensionMismatch,
        "pooled_logits has {} elements, expected h_i*n_windows = {}",
        pooled_logits.len(),
        h_i * windows.len()
    );
    // Teacher pooling after softmax: P_h,g = Σ_{j∈W_g} p_h,j
    // (members ascending — the deterministic accumulation order).
    let mut teacher_win = vec![0.0f32; h_i * windows.len()];
    for (g, w) in windows.iter().enumerate() {
        for h in 0..h_i {
            let mut acc = 0.0f32;
            for t in w.members.clone() {
                acc += teacher_token[h * span + t];
            }
            teacher_win[h * windows.len() + g] = acc;
        }
    }
    shared_lse_kl(&teacher_win, pooled_logits, h_i, windows.len())
}

/// Averages the per-head Main-Branch probabilities into the `H_I` group-averaged teacher rows (Eq. 9): the `H_q` heads partition into `H_I` contiguous groups of `H_q/H_I`.
///
/// `probs` is `[H_q][span]` (from [`crate::selected_attention_probs`]); returns `[H_I][span]`.
///
/// # Errors
/// [`deepinfer_core::Error::InvalidArgument`] when `H_q` is not divisible by `H_I`; [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement.
pub fn group_average(probs: &[f32], h_q: usize, h_i: usize, span: usize) -> Result<Vec<f32>> {
    ensure!(h_i >= 1, InvalidArgument, "h_i must be >= 1");
    ensure!(h_q >= h_i, InvalidArgument, "h_q ({h_q}) must be >= h_i ({h_i})");
    ensure!(
        h_q % h_i == 0,
        InvalidArgument,
        "h_q ({h_q}) is not a multiple of h_i ({h_i}) — the contiguous groups H_h have size H_q/H_I"
    );
    ensure!(span >= 1, InvalidArgument, "span must be >= 1");
    ensure!(
        probs.len() == h_q * span,
        DimensionMismatch,
        "probs has {} elements, expected h_q*span = {}",
        probs.len(),
        h_q * span
    );
    let group = h_q / h_i;
    let mut out = vec![0.0f32; h_i * span];
    for h in 0..h_i {
        for t in 0..span {
            let mut acc = 0.0f32;
            for l in h * group..(h + 1) * group {
                acc += probs[l * span + t];
            }
            out[h * span + t] = acc / group as f32;
        }
    }
    Ok(out)
}

/// The Softmax-Pool backward (Eq. 17): gradients of the pooled keys back into the member keys and the probe `q̂`.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolBackward {
    /// `∂L/∂k_j` — row-major `[rows][d_I]`, w.r.t. the rotated+normed key rows (zero rows outside the loss windows).
    pub dk: Vec<f32>,
    /// `∂L/∂q̂` — `[d_I]`.
    pub dqhat: Vec<f32>,
}

/// Propagates the pooled-key gradients `∂L/∂k̄_g` (row-major `[n_windows][d_I]`, one entry per [`IndexKeyState::windows`] entry — zero for windows outside the loss) into `∂L/∂k_j` and `∂L/∂q̂`.
///
/// The two paths of Eq. 17: the direct `w_j·∂L/∂k̄_g` and the softmax-weight path `∂L/∂z_j = w_j·⟨∂L/∂k̄_g, k_j − k̄_g⟩` (through the pooling weights, which every member key of the window influences).
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::Numerical`] on non-finite gradients.
pub fn softmax_pool_backward(state: &IndexKeyState, d_pooled: &[f32]) -> Result<PoolBackward> {
    let (di, rows) = (state.d_index(), state.rows());
    let n_win = state.windows().len();
    ensure!(
        d_pooled.len() == n_win * di,
        DimensionMismatch,
        "d_pooled has {} elements, expected n_windows*d_I = {n_win} * {di}",
        d_pooled.len()
    );
    for (i, &v) in d_pooled.iter().enumerate() {
        ensure!(v.is_finite(), Numerical, "d_pooled[{i}] is not finite ({v})");
    }
    let scale = 1.0 / (di as f32).sqrt();
    let mut dk = vec![0.0f32; rows * di];
    let mut dqhat = vec![0.0f32; di];
    for (g, win) in state.windows().iter().enumerate() {
        let dkb = &d_pooled[g * di..(g + 1) * di];
        if dkb.iter().all(|&v| v == 0.0) {
            continue; // window outside the loss
        }
        // The pooling weights (members ascending — the same softmax
        // the forward pool computed).
        let members: Vec<usize> = (win.start..win.start + win.members).collect();
        let z: Vec<f32> = members
            .iter()
            .map(|&j| deepinfer_core::math::dot(state.qhat(), &state.keys()[j * di..(j + 1) * di]) * scale)
            .collect();
        let w = softmax(&z);
        // k̄_g and the per-member ⟨∂L/∂k̄_g, k_j − k̄_g⟩.
        let mut kbar = vec![0.0f32; di];
        for (jj, &j) in members.iter().enumerate() {
            let k = &state.keys()[j * di..(j + 1) * di];
            for d in 0..di {
                kbar[d] += w[jj] * k[d];
            }
        }
        for (jj, &j) in members.iter().enumerate() {
            let k = &state.keys()[j * di..(j + 1) * di];
            let mut gk = 0.0f32;
            for d in 0..di {
                gk += dkb[d] * (k[d] - kbar[d]);
            }
            let dz = w[jj] * gk;
            let dkj = &mut dk[j * di..(j + 1) * di];
            for d in 0..di {
                dkj[d] += w[jj] * dkb[d] + dz * state.qhat()[d] * scale;
            }
            // ∂L/∂q̂ accumulates the softmax-weight path of every member.
            for d in 0..di {
                dqhat[d] += dz * k[d] * scale;
            }
        }
    }
    Ok(PoolBackward { dk, dqhat })
}

/// The calibration-mean initializer `q̂ = 𝔼[q^I]` (Appendix E Eq. 41): the mean of the index query rows over positions and all `H_I` heads — the unique minimizer of `𝔼_q[D_KL(w_g ‖ p_g)]` over query-independent pooling weights, so pooling at initialization behaves like the exact within-window distribution.
///
/// `iq_rows` is `[n][H_I·d_I]` (from [`crate::index_query_rows`]); returns `[d_I]`.
///
/// # Errors
/// [`deepinfer_core::Error::InvalidArgument`] on empty rows; [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement.
pub fn qhat_calibration_mean(iq_rows: &[f32], h_i: usize, d_i: usize) -> Result<Vec<f32>> {
    ensure!(h_i >= 1, InvalidArgument, "h_i must be >= 1");
    ensure!(d_i >= 1, InvalidArgument, "d_i must be >= 1");
    ensure!(!iq_rows.is_empty(), InvalidArgument, "iq_rows is empty (calibrate on at least one query)");
    ensure!(
        iq_rows.len() % (h_i * d_i) == 0,
        DimensionMismatch,
        "iq_rows has {} elements, not a multiple of h_i*d_i = {}",
        iq_rows.len(),
        h_i * d_i
    );
    let n = iq_rows.len() / (h_i * d_i);
    let mut qhat = vec![0.0f32; d_i];
    for row in 0..n {
        for h in 0..h_i {
            let base = row * h_i * d_i + h * d_i;
            for (d, &v) in iq_rows[base..base + d_i].iter().enumerate() {
                qhat[d] += v;
            }
        }
    }
    let total = (n * h_i) as f32;
    for v in qhat.iter_mut() {
        *v /= total;
    }
    Ok(qhat)
}

/// The fused per-query window-level loss — the reference form of the §4.2.3 fused kernel ("recomputes scores for the Main Branch and the indexer... within each four-token compression window, score gradients are reduced").
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerKl {
    /// The window-level [`KlTerm`].
    pub term: KlTerm,
    /// `∂L/∂q^I_h` — row-major `[H_I][d_I]`, w.r.t. the rotated+normed query rows (pre-projection).
    pub d_query_rows: Vec<f32>,
    /// The Softmax-Pool backward into the member keys and `q̂`.
    pub pool: PoolBackward,
    /// The loss windows (span-relative member ranges).
    pub windows: Vec<LossWindow>,
}

/// Computes the fused window-level Index-Branch KL loss for ONE query.
///
/// * `iq_rows` — the query's index rows `[H_I·d_I]` (from [`crate::index_query_rows`]);
/// * `state` — the layer's [`IndexKeyState`] (the compressed cache);
/// * `selection` — the query's selected blocks ([`crate::BlockSelection::blocks`]);
/// * `span_of_block` — the causal span ranges of the selected blocks (the [`crate::selected_attention_probs`] walk);
/// * `teacher_token` — the group-averaged teacher over the span (`[H_I][span]`, from [`group_average`]); it is restricted to `S'` (the loss windows, local block excluded) and renormalized per head inside, per §3.4.2.
///
/// # Errors
/// Propagates [`window_level_kl`] / [`softmax_pool_backward`]; [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::Numerical`] when the loss window set is empty (the local-block exclusion left nothing).
pub fn indexer_kl_window_loss(
    cfg: &Msa2Config,
    iq_rows: &[f32],
    state: &IndexKeyState,
    selection: &[i32],
    position: u32,
    span_of_block: &[(u32, std::ops::Range<usize>)],
    teacher_token: &[f32],
) -> Result<IndexerKl> {
    let (di, hi) = (cfg.index_dim, cfg.index_heads);
    ensure!(
        iq_rows.len() == hi * di,
        DimensionMismatch,
        "iq_rows has {} elements, expected H_I*d_I = {}",
        iq_rows.len(),
        hi * di
    );
    ensure!(
        !teacher_token.is_empty() && teacher_token.len() % hi == 0,
        DimensionMismatch,
        "teacher_token has {} elements, not a positive multiple of h_i = {hi}",
        teacher_token.len()
    );
    let span = teacher_token.len() / hi;
    // The span table must tile exactly [0, span): the selected blocks'
    // causal ranges, ascending and contiguous — the same walk
    // [`crate::selected_attention_probs`] produces (the teacher and
    // the table must describe the SAME selected set).
    {
        let mut cursor = 0usize;
        let mut ok = true;
        for (i, (b, r)) in span_of_block.iter().enumerate() {
            if r.start != cursor || r.end <= r.start {
                ok = false;
                break;
            }
            if i > 0 && *b <= span_of_block[i - 1].0 {
                ok = false;
                break;
            }
            cursor = r.end;
        }
        ensure!(
            ok && cursor == span,
            DimensionMismatch,
            "span_of_block does not tile [0, span): the table covers {cursor} rows against the teacher's span {span} (pass the SELECTED blocks' causal ranges, the selected_attention_probs walk)"
        );
    }
    let windows = loss_windows(cfg, state, selection, position, span_of_block);
    ensure!(
        !windows.is_empty(),
        Numerical,
        "the loss window set is empty (selection or the local-block exclusion left no windows)"
    );
    // Restrict the teacher to S' (the loss windows) and renormalize per
    // head — §3.4.2: "we exclude the local block from the selected set S
    // when computing BOTH the teacher and student distributions".
    // Softmax over S' is exactly the renormalization of the full-span
    // softmax restricted to S', so the group-averaged teacher rows sum
    // to 1 over the loss windows.
    let mut teacher_prime = vec![0.0f32; hi * span];
    for h in 0..hi {
        let mut total = 0.0f32;
        for w in &windows {
            for t in w.members.clone() {
                total += teacher_token[h * span + t];
            }
        }
        ensure!(
            total > 0.0,
            Numerical,
            "head {h}: the teacher mass over the loss windows is zero (no selected non-local mass)"
        );
        let inv = 1.0 / total;
        for w in &windows {
            for t in w.members.clone() {
                teacher_prime[h * span + t] = teacher_token[h * span + t] * inv;
            }
        }
    }
    // Student logits over the loss windows: s̄_h,g = ⟨q_h, k̄_g⟩/√d_I
    // (heads outermost, windows ascending — the deterministic walk).
    let scale = 1.0 / (di as f32).sqrt();
    let n_win = windows.len();
    let mut pooled_logits = vec![0.0f32; hi * n_win];
    for g in 0..n_win {
        let kbar = &state.pooled()[windows[g].window * di..(windows[g].window + 1) * di];
        for h in 0..hi {
            pooled_logits[h * n_win + g] = deepinfer_core::math::dot(&iq_rows[h * di..(h + 1) * di], kbar) * scale;
        }
    }
    let term = window_level_kl(&teacher_prime, span, &windows, &pooled_logits, hi)?;
    // ∂L/∂q_h = (1/√d_I) Σ_g (dlogits)_{h,g} · k̄_g.
    let mut d_query_rows = vec![0.0f32; hi * di];
    for g in 0..n_win {
        let kbar = &state.pooled()[windows[g].window * di..(windows[g].window + 1) * di];
        for h in 0..hi {
            let d = term.dlogits[h * n_win + g];
            let dq = &mut d_query_rows[h * di..(h + 1) * di];
            for (dq, &k) in dq.iter_mut().zip(kbar.iter()) {
                *dq += d * k * scale;
            }
        }
    }
    // ∂L/∂k̄_g = (1/√d_I) Σ_h (dlogits)_{h,g} · q_h, scattered to the
    // state's window order.
    let mut d_pooled = vec![0.0f32; state.windows().len() * di];
    for g in 0..n_win {
        let wi = windows[g].window;
        for h in 0..hi {
            let d = term.dlogits[h * n_win + g];
            let qh = &iq_rows[h * di..(h + 1) * di];
            let dp = &mut d_pooled[wi * di..(wi + 1) * di];
            for (dp, &q) in dp.iter_mut().zip(qh.iter()) {
                *dp += d * q * scale;
            }
        }
    }
    let pool = softmax_pool_backward(state, &d_pooled)?;
    Ok(IndexerKl { term, d_query_rows, pool, windows })
}

/// The projection backward for the whole Index Branch: walks the rotated+normed row gradients back through the RoPE conjugate (transpose) and the no-gain RMSNorm into the weight matrices `∂L/∂W^{IQ}` (`[H_I·d_I, hidden]`) and `∂L/∂W^{IK}` (`[d_I, hidden]`), plus `∂L/∂q̂`.
///
/// * `dq` — `[s_q][H_I·d_I]` (from [`IndexerKl::d_query_rows`]), `dq_positions` — the query rows' positions, `x_q` — `[s_q][hidden]` (the inputs [`crate::index_query_rows`] was called with), `w_iq` — the query projection `[H_I·d_I, hidden]`;
/// * `dk` — `[rows][d_I]` (from [`PoolBackward::dk`]), `x_k` — `[rows][hidden]` (the inputs [`crate::index_key_rows`] was called with), `positions_k` — the key rows' positions, `w_ik` — the key projection `[d_I, hidden]`;
/// * `dqhat` — `[d_I]` (from [`PoolBackward::dqhat`]).
///
/// The chain per row: the conjugate rotation undoes RoPE (rotations are orthogonal), the no-gain RMSNorm backward is `dy = (dz − z·⟨dz,z⟩/n)/s` with `z = y/s` and `y = W x` recomputed by the deterministic house projection, and `∂L/∂W = dy ⊗ x` accumulates row-major.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::OutOfRange`] on positions beyond the rope cache.
pub fn projection_backward(
    cfg: &Msa2Config,
    rope: &Rope,
    w_iq: &[f32],
    w_ik: &[f32],
    dq: &[f32],
    dq_positions: &[u32],
    x_q: &[f32],
    dk: &[f32],
    x_k: &[f32],
    positions_k: &[u32],
    dqhat: &[f32],
) -> Result<ProjectionGradients> {
    let (hidden, di, hi) = (cfg.hidden_size, cfg.index_dim, cfg.index_heads);
    let s_q = x_q.len() / hidden;
    ensure!(
        dq.len() == s_q * hi * di,
        DimensionMismatch,
        "dq has {} elements, expected s_q*H_I*d_I = {}",
        dq.len(),
        s_q * hi * di
    );
    ensure!(
        dq_positions.len() == s_q,
        DimensionMismatch,
        "dq_positions has {} entries, expected s_q = {s_q}",
        dq_positions.len()
    );
    ensure!(
        x_q.len() == s_q * hidden,
        DimensionMismatch,
        "x_q has {} elements, expected s_q*hidden = {}",
        x_q.len(),
        s_q * hidden
    );
    ensure!(
        w_iq.len() == hi * di * hidden,
        DimensionMismatch,
        "w_iq has {} elements, expected H_I*d_I*hidden = {}",
        w_iq.len(),
        hi * di * hidden
    );
    let rows = x_k.len() / hidden;
    ensure!(
        dk.len() == rows * di,
        DimensionMismatch,
        "dk has {} elements, expected rows*d_I = {}",
        dk.len(),
        rows * di
    );
    ensure!(
        x_k.len() == rows * hidden,
        DimensionMismatch,
        "x_k has {} elements, expected rows*hidden = {}",
        x_k.len(),
        rows * hidden
    );
    ensure!(
        positions_k.len() == rows,
        DimensionMismatch,
        "positions_k has {} entries, expected rows = {rows}",
        positions_k.len()
    );
    ensure!(
        w_ik.len() == di * hidden,
        DimensionMismatch,
        "w_ik has {} elements, expected d_I*hidden = {}",
        w_ik.len(),
        di * hidden
    );
    ensure!(dqhat.len() == di, DimensionMismatch, "dqhat has {} elements, expected d_I = {di}", dqhat.len());

    // ---- Query side: dW^{IQ} ----
    // 1. Conjugate-rotate dq per head at the query positions.
    let mut dz = dq.to_vec();
    for h in 0..hi {
        rope.apply_conjugate_at(dq_positions, &mut dz, hi * di, h * di)?;
    }
    // 2. RMSNorm backward per (row, head): recompute y = W^{IQ} x and
    // z = y/s, then dy = (dz − z·⟨dz,z⟩/n)/s.
    let mut dw_iq = vec![0.0f32; hi * di * hidden];
    if s_q > 0 {
        let mut y = vec![0.0f32; s_q * hi * di];
        project_xwt(&mut y, w_iq, x_q, s_q, hidden, hi * di);
        for i in 0..s_q {
            let x = &x_q[i * hidden..(i + 1) * hidden];
            let y_row = &mut y[i * hi * di..(i + 1) * hi * di];
            let dz_row = &dz[i * hi * di..(i + 1) * hi * di];
            for h in 0..hi {
                let yh = &mut y_row[h * di..(h + 1) * di];
                let dzh = &dz_row[h * di..(h + 1) * di];
                let s = (deepinfer_core::norm::rms_mean_square(yh) + NORM_EPS).sqrt();
                let inv = 1.0 / s;
                for v in yh.iter_mut() {
                    *v *= inv;
                }
                let mut dot_dz_z = 0.0f32;
                for (a, b) in dzh.iter().zip(yh.iter()) {
                    dot_dz_z += a * b;
                }
                let mean = dot_dz_z / di as f32;
                for r in 0..di {
                    let dy = (dzh[r] - yh[r] * mean) * inv;
                    let dwr = &mut dw_iq[(h * di + r) * hidden..(h * di + r + 1) * hidden];
                    for (dw, &xv) in dwr.iter_mut().zip(x.iter()) {
                        *dw += dy * xv;
                    }
                }
            }
        }
    }

    // ---- Key side: dW^{IK} ----
    let mut dzk = dk.to_vec();
    rope.apply_conjugate_at(positions_k, &mut dzk, di, 0)?;
    let mut dw_ik = vec![0.0f32; di * hidden];
    if rows > 0 {
        let mut y = vec![0.0f32; rows * di];
        project_xwt(&mut y, w_ik, x_k, rows, hidden, di);
        for j in 0..rows {
            let x = &x_k[j * hidden..(j + 1) * hidden];
            let yh = &mut y[j * di..(j + 1) * di];
            let dzh = &dzk[j * di..(j + 1) * di];
            let s = (deepinfer_core::norm::rms_mean_square(yh) + NORM_EPS).sqrt();
            let inv = 1.0 / s;
            for v in yh.iter_mut() {
                *v *= inv;
            }
            let mut dot_dz_z = 0.0f32;
            for (a, b) in dzh.iter().zip(yh.iter()) {
                dot_dz_z += a * b;
            }
            let mean = dot_dz_z / di as f32;
            for r in 0..di {
                let dy = (dzh[r] - yh[r] * mean) * inv;
                let dwr = &mut dw_ik[r * hidden..(r + 1) * hidden];
                for (dw, &xv) in dwr.iter_mut().zip(x.iter()) {
                    *dw += dy * xv;
                }
            }
        }
    }
    Ok(ProjectionGradients { dw_iq, dw_ik, dqhat: dqhat.to_vec() })
}

/// The weight gradients of the Index Branch (the outputs of [`projection_backward`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionGradients {
    /// `∂L/∂W^{IQ}` — `[H_I·d_I, hidden]`.
    pub dw_iq: Vec<f32>,
    /// `∂L/∂W^{IK}` — `[d_I, hidden]`.
    pub dw_ik: Vec<f32>,
    /// `∂L/∂q̂` — `[d_I]`.
    pub dqhat: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::{project_c_rows, selected_attention_probs};
    use crate::indexer::{index_key_rows, index_query_rows, IndexKeyState};
    use crate::weights::Msa2Weights;
    use deepinfer_core::prop::{prop, random_vec};
    use deepinfer_core::rng::Philox;

    fn small_cfg() -> Msa2Config {
        Msa2Config {
            hidden_size: 8,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            index_heads: 2,
            index_dim: 8,
            index_rotary_dim: 4,
            block_size: 4,
            topk_blocks: 4,
            compress_window: 2,
            lookahead: 1,
            hbm_layers: 2,
            rope_base: 10000.0,
            rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
            sink_blocks: 1,
            local_blocks: 1,
            max_position: 64,
        }
    }

    fn rope_i(cfg: &Msa2Config) -> Rope {
        Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap()
    }

    fn rope_m(cfg: &Msa2Config) -> Rope {
        Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap()
    }

    /// Central-difference check of an analytic gradient vector.
    fn fd_check(base: &[f32], d: &[f32], f: impl Fn(&[f32]) -> f32, tol: f32, ctx: &str) {
        let h = 1e-2f32;
        for idx in 0..base.len() {
            let mut up = base.to_vec();
            up[idx] += h;
            let mut dn = base.to_vec();
            dn[idx] -= h;
            let fd = (f(&up) - f(&dn)) / (2.0 * h);
            assert!((fd - d[idx]).abs() < tol, "{ctx}[{idx}]: analytic {} vs fd {fd}", d[idx]);
        }
    }

    fn normalized_teacher(rng: &mut Philox, h_i: usize, items: usize) -> Vec<f32> {
        let mut teacher = vec![0.0f32; h_i * items];
        for h in 0..h_i {
            let row: Vec<f32> = (0..items).map(|_| rng.next_f32() + 0.05).collect();
            let s: f32 = row.iter().sum();
            for (t, v) in row.iter().enumerate() {
                teacher[h * items + t] = v / s;
            }
        }
        teacher
    }

    #[test]
    fn shared_lse_matches_two_term_form() {
        // L_KL (shared form) == L_distill + L_head (Eq. 10 + 11),
        // up to f32 accumulation.
        let (h_i, items) = (3usize, 7usize);
        let mut rng = Philox::new(0x81, 3);
        let logits: Vec<f32> = (0..h_i * items).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
        let teacher = normalized_teacher(&mut rng, h_i, items);
        let term = shared_lse_kl(&teacher, &logits, h_i, items).unwrap();

        // L_distill: per-head softmax students, KL(p_h || p̂_h).
        let mut l_distill = 0.0f32;
        for h in 0..h_i {
            let row = &logits[h * items..(h + 1) * items];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = row.iter().map(|&s| (s - m).exp()).sum();
            for t in 0..items {
                let p = teacher[h * items + t];
                let ph = (row[t] - m).exp() / z;
                l_distill += p * ((p + 1e-12).ln() - (ph + 1e-12).ln()) / h_i as f32;
            }
        }
        // L_head: KL(u || π), π = softmax(L_h).
        let l_h: Vec<f32> = (0..h_i)
            .map(|h| {
                let row = &logits[h * items..(h + 1) * items];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = row.iter().map(|&s| (s - m).exp()).sum();
                m + z.ln()
            })
            .collect();
        let m = l_h.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = l_h.iter().map(|&l| (l - m).exp()).sum();
        let l_head: f32 = l_h
            .iter()
            .map(|&l| {
                let pi = (l - m).exp() / z;
                (1.0 / h_i as f32) * ((1.0 / h_i as f32).ln() - (pi + 1e-12).ln())
            })
            .sum();
        let two_term = l_distill + l_head;
        assert!((term.loss - two_term).abs() < 1e-2, "shared form {} vs two-term {two_term}", term.loss);
        let mass: f32 = term.head_masses.iter().sum();
        assert!((mass - 1.0).abs() < 1e-5);
    }

    #[test]
    fn shared_lse_gradient_matches_finite_differences() {
        let (h_i, items) = (2usize, 5usize);
        let mut rng = Philox::new(0x82, 3);
        let logits: Vec<f32> = (0..h_i * items).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
        let teacher = normalized_teacher(&mut rng, h_i, items);
        let term = shared_lse_kl(&teacher, &logits, h_i, items).unwrap();
        let t = teacher.clone();
        fd_check(&logits, &term.dlogits, |l| shared_lse_kl(&t, l, h_i, items).unwrap().loss, 2e-2, "dlogits");
    }

    #[test]
    fn uniform_logits_have_uniform_masses_and_zero_loss() {
        let (h_i, items) = (4usize, 6usize);
        let logits = vec![0.5f32; h_i * items];
        let teacher = vec![1.0f32 / items as f32; h_i * items];
        let term = shared_lse_kl(&teacher, &logits, h_i, items).unwrap();
        for &m in &term.head_masses {
            assert!((m - 1.0 / h_i as f32).abs() < 1e-6, "head mass {m}");
        }
        assert!(term.loss.abs() < 1e-5, "loss {}", term.loss);
        assert!(term.dlogits.iter().all(|&d| d.abs() < 1e-6));
    }

    #[test]
    fn group_average_pools_contiguous_heads() {
        let (h_q, h_i, span) = (4usize, 2usize, 3usize);
        let probs: Vec<f32> = [[0.5f32, 0.5, 0.0], [0.25, 0.25, 0.5], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4]].concat();
        let avg = group_average(&probs, h_q, h_i, span).unwrap();
        let expect = [0.375f32, 0.375, 0.25, 0.2, 0.25, 0.55];
        for (a, &e) in avg.iter().zip(expect.iter()) {
            assert!((a - e).abs() < 1e-6);
        }
        assert!(group_average(&probs, 3, 2, span).is_err(), "h_q not divisible by h_i is rejected");
    }

    #[test]
    fn qhat_calibration_mean_averages_positions_and_heads() {
        let (h_i, d_i, n) = (2usize, 3usize, 4usize);
        let iq: Vec<f32> = (0..n * h_i * d_i).map(|i| i as f32).collect();
        let qhat = qhat_calibration_mean(&iq, h_i, d_i).unwrap();
        let expect: Vec<f32> = (0..d_i)
            .map(|d| {
                (0..n).map(|r| (0..h_i).map(|h| iq[(r * h_i + h) * d_i + d]).sum::<f32>()).sum::<f32>()
                    / (n * h_i) as f32
            })
            .collect();
        assert_eq!(qhat, expect);
        assert!(qhat_calibration_mean(&[], h_i, d_i).is_err());
    }

    #[test]
    fn pool_backward_matches_finite_differences() {
        let (di, w, members) = (4usize, 2usize, 2usize);
        let rows = w * members;
        let mut rng = Philox::new(0x83, 3);
        let keys: Vec<f32> = random_vec(&mut rng, rows * di, 1.0);
        let qhat: Vec<f32> = random_vec(&mut rng, di, 1.0);
        let d_pooled: Vec<f32> = random_vec(&mut rng, w * di, 1.0);
        let mut state = IndexKeyState::new(di, w, &qhat).unwrap();
        for r in 0..rows {
            state.append(&keys[r * di..(r + 1) * di], 0).unwrap();
        }
        let pb = softmax_pool_backward(&state, &d_pooled).unwrap();

        let scale = 1.0 / (di as f32).sqrt();
        let pool_of = |keys: &[f32], qh: &[f32], g: usize| -> Vec<f32> {
            let idx: Vec<usize> = (g * members..g * members + members).collect();
            let z: Vec<f32> =
                idx.iter().map(|&j| deepinfer_core::math::dot(qh, &keys[j * di..(j + 1) * di]) * scale).collect();
            let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let acc: f32 = z.iter().map(|&s| (s - m).exp()).sum();
            (0..di)
                .map(|d| {
                    z.iter().zip(idx.iter()).map(|(&zz, &j)| ((zz - m).exp() / acc) * keys[j * di + d]).sum::<f32>()
                })
                .collect()
        };
        let loss = |keys: &[f32], qh: &[f32]| -> f32 {
            (0..w).map(|g| deepinfer_core::math::dot(&d_pooled[g * di..(g + 1) * di], &pool_of(keys, qh, g))).sum()
        };
        fd_check(&keys, &pb.dk, |k| loss(k, &qhat), 2e-2, "dk");
        fd_check(&qhat, &pb.dqhat, |qh| loss(&keys, qh), 2e-2, "dqhat");
    }

    #[test]
    fn fused_window_loss_excludes_local_block_and_matches_fd() {
        let cfg = small_cfg();
        let (hi, di, bsz, w) = (cfg.index_heads, cfg.index_dim, cfg.block_size, cfg.compress_window);
        let mut rng = Philox::new(0x84, 3);
        let wt = Msa2Weights::from_config(&cfg, &mut rng);
        let n = bsz * 3;
        let x: Vec<f32> = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let positions: Vec<u32> = (0..n as u32).collect();
        let rope = rope_i(&cfg);
        let mut state = IndexKeyState::new(di, w, &wt.qhat).unwrap();
        let keys = index_key_rows(&wt, &cfg, &rope, &x, n, &positions).unwrap();
        for r in 0..n {
            state.append(&keys[r * di..(r + 1) * di], 0).unwrap();
        }
        let q = index_query_rows(&wt, &cfg, &rope, &x[(n - 1) * cfg.hidden_size..], 1, &[n as u32 - 1]).unwrap();
        let selection: Vec<i32> = vec![0, 1, 2];
        let position = n as u32 - 1; // local block 2
        let span_of_block = vec![(0u32, 0usize..bsz), (1u32, bsz..2 * bsz), (2u32, 2 * bsz..n)];
        let span = n;
        let teacher_token = vec![1.0f32 / span as f32; hi * span];

        let out =
            indexer_kl_window_loss(&cfg, &q, &state, &selection, position, &span_of_block, &teacher_token).unwrap();
        // Windows (W=2, rows 0..12): 0:(0,1) 1:(2,3) 2:(4,5) 3:(6,7)
        // 4:(8,9) 5:(10,11). Windows 4 and 5 belong to the local
        // block (block 2) and are excluded.
        for lw in &out.windows {
            assert!(lw.window < 4, "local-block window {} joined the loss", lw.window);
        }
        assert_eq!(out.windows.len(), 4);
        // Teacher windows: the span teacher (uniform 1/span) is
        // restricted to S' (8 non-local rows) and renormalized —
        // P_h,g = 2/(span - bsz) each, rows summing to 1.
        for h in 0..hi {
            for g in 0..4 {
                assert!((out.term.teacher[h * 4 + g] - 2.0 / (span - bsz) as f32).abs() < 1e-6);
            }
        }
        // FD check of d_query_rows against the FUSED loss as a pure
        // function of the query's index rows (end-to-end through the
        // window logits and the shared-LSE KL, with the S' teacher
        // restriction inside).
        fd_check(
            &q,
            &out.d_query_rows,
            |iq| {
                indexer_kl_window_loss(&cfg, iq, &state, &selection, position, &span_of_block, &teacher_token)
                    .unwrap()
                    .term
                    .loss
            },
            2e-2,
            "d_query_rows",
        );
    }

    #[test]
    fn projection_backward_matches_finite_differences() {
        // L(w) = ⟨index_query_rows(w_iq), dq⟩ + ⟨index_key_rows(w_ik), dk⟩
        // — dL/dw must match projection_backward through the full
        // RoPE-conjugate + RMSNorm chain.
        let cfg = small_cfg();
        let (hi, di, hidden) = (cfg.index_heads, cfg.index_dim, cfg.hidden_size);
        let mut rng = Philox::new(0x88, 3);
        let wt = Msa2Weights::from_config(&cfg, &mut rng);
        let n = 3usize;
        let x: Vec<f32> = random_vec(&mut rng, n * hidden, 1.0);
        let positions: Vec<u32> = (0..n as u32).collect();
        let rope = rope_i(&cfg);
        let dq: Vec<f32> = random_vec(&mut rng, hi * di, 0.5);
        let dk: Vec<f32> = random_vec(&mut rng, n * di, 0.5);
        let dqhat: Vec<f32> = random_vec(&mut rng, di, 0.5);

        // The FD loss: recompute the forward rows under (w_iq, w_ik)
        // and take the plain inner products.
        let loss = |w_iq: &[f32], w_ik: &[f32]| -> f32 {
            let mut w = Msa2Weights::from_config(&cfg, &mut Philox::new(1, 1));
            w.w_iq = w_iq.to_vec();
            w.w_ik = w_ik.to_vec();
            let q = index_query_rows(&w, &cfg, &rope, &x[(n - 1) * hidden..], 1, &[n as u32 - 1]).unwrap();
            let k = index_key_rows(&w, &cfg, &rope, &x, n, &positions).unwrap();
            let mut l = 0.0f32;
            for (a, b) in q.iter().zip(dq.iter()) {
                l += a * b;
            }
            for (a, b) in k.iter().zip(dk.iter()) {
                l += a * b;
            }
            l
        };
        let grads = projection_backward(
            &cfg,
            &rope,
            &wt.w_iq,
            &wt.w_ik,
            &dq,
            &[n as u32 - 1],
            &x[(n - 1) * hidden..],
            &dk,
            &x,
            &positions,
            &dqhat,
        )
        .unwrap();
        // FD over a sample of entries (the chain is uniform across
        // entries; the full sweep is slow).
        let h = 1e-2f32;
        for idx in [0usize, 7, 13, hi * di * hidden - 1] {
            let mut up = wt.w_iq.clone();
            up[idx] += h;
            let mut dn = wt.w_iq.clone();
            dn[idx] -= h;
            let fd = (loss(&up, &wt.w_ik) - loss(&dn, &wt.w_ik)) / (2.0 * h);
            assert!((fd - grads.dw_iq[idx]).abs() < 2e-2, "dw_iq[{idx}]: analytic {} vs fd {fd}", grads.dw_iq[idx]);
        }
        for idx in [0usize, 5, di * hidden - 1] {
            let mut up = wt.w_ik.clone();
            up[idx] += h;
            let mut dn = wt.w_ik.clone();
            dn[idx] -= h;
            let fd = (loss(&wt.w_iq, &up) - loss(&wt.w_iq, &dn)) / (2.0 * h);
            assert!((fd - grads.dw_ik[idx]).abs() < 2e-2, "dw_ik[{idx}]: analytic {} vs fd {fd}", grads.dw_ik[idx]);
        }
        // dqhat is a pass-through.
        assert_eq!(grads.dqhat, dqhat);
    }

    #[test]
    fn sgd_on_the_loss_pulls_student_toward_teacher() {
        let (h_i, items) = (2usize, 6usize);
        let mut rng = Philox::new(0x85, 3);
        let mut logits: Vec<f32> = (0..h_i * items).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut teacher = vec![0.0f32; h_i * items];
        for h in 0..h_i {
            teacher[h * items + (h % items)] = 1.0;
        }
        let first = shared_lse_kl(&teacher, &logits, h_i, items).unwrap().loss;
        let lr = 0.5f32;
        for _ in 0..50 {
            let term = shared_lse_kl(&teacher, &logits, h_i, items).unwrap();
            for (s, d) in logits.iter_mut().zip(term.dlogits.iter()) {
                *s -= lr * d;
            }
        }
        let last = shared_lse_kl(&teacher, &logits, h_i, items).unwrap().loss;
        assert!(last < first, "loss did not decrease: {first} -> {last}");
    }

    #[test]
    fn property_shared_lse_kl_is_deterministic_and_nonnegative() {
        prop("m4 kl shared-lse", 0x86, 16, |it, rng| {
            let h_i = 1 + it as usize % 4;
            let items = 2 + it as usize % 6;
            let logits: Vec<f32> = random_vec(rng, h_i * items, 2.0);
            let teacher = normalized_teacher(rng, h_i, items);
            let a = shared_lse_kl(&teacher, &logits, h_i, items)?;
            let b = shared_lse_kl(&teacher, &logits, h_i, items)?;
            assert_eq!(a, b, "bit-identical replay");
            assert!(a.loss >= -1e-4, "negative loss {}", a.loss);
            Ok(())
        });
    }

    #[test]
    fn fused_loss_runs_against_the_reference_attention_teacher() {
        let cfg = small_cfg();
        let (hi, di, bsz, w, dh) = (cfg.index_heads, cfg.index_dim, cfg.block_size, cfg.compress_window, cfg.head_dim);
        let mut rng = Philox::new(0x87, 3);
        let wt = Msa2Weights::from_config(&cfg, &mut rng);
        let n = bsz * 3;
        let x: Vec<f32> = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let positions: Vec<u32> = (0..n as u32).collect();

        let mut cache = crate::attn::SharedKvCache::new(dh, cfg.rotary_dim, bsz).unwrap();
        let c = project_c_rows(&wt, &cfg, &x, n).unwrap();
        for (j, &p) in positions.iter().enumerate() {
            cache.append_c_row(&c[j * dh..(j + 1) * dh], p, &rope_m(&cfg)).unwrap();
        }
        let selection = vec![vec![0, 1, 2]];
        let mq = crate::attn::project_main_queries(
            &wt,
            &cfg,
            &rope_m(&cfg),
            &x[(n - 1) * cfg.hidden_size..],
            1,
            &[n as u32 - 1],
        )
        .unwrap();
        let probs = selected_attention_probs(&cfg, &mq, &cache, &selection, &[n as u32 - 1]).unwrap();
        let span = probs[0].len() / cfg.q_heads;
        let teacher = group_average(&probs[0], cfg.q_heads, hi, span).unwrap();

        let mut state = IndexKeyState::new(di, w, &wt.qhat).unwrap();
        let keys = index_key_rows(&wt, &cfg, &rope_i(&cfg), &x, n, &positions).unwrap();
        for r in 0..n {
            state.append(&keys[r * di..(r + 1) * di], 0).unwrap();
        }
        let iq =
            index_query_rows(&wt, &cfg, &rope_i(&cfg), &x[(n - 1) * cfg.hidden_size..], 1, &[n as u32 - 1]).unwrap();
        let span_of_block = vec![(0u32, 0usize..bsz), (1u32, bsz..2 * bsz), (2u32, 2 * bsz..n)];
        let out =
            indexer_kl_window_loss(&cfg, &iq, &state, &selection[0], n as u32 - 1, &span_of_block, &teacher).unwrap();
        assert!(out.term.loss.is_finite());
        assert!(out.term.loss >= -1e-4);
        for h in 0..hi {
            let s: f32 = out.term.teacher.iter().skip(h * out.windows.len()).take(out.windows.len()).sum();
            assert!(s > 0.0 && s <= 1.0 + 1e-5, "teacher row sum {s}");
        }
    }
}
