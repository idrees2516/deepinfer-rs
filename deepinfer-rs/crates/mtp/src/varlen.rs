//! Variable-length MTP scheduling and data-parallel draft-width
//! synchronization — port of upstream `csrc/engine/mtp_varlen.hpp`
//! (commit `7008148`).
//!
//! Upstream picks the speculative verification width `Q` (total rows =
//! one golden row per request plus the draft rows under verification)
//! from a measured per-batch-size **perf curve** (cumulative accept-rate
//! prefix products plus a linear timing model), then synchronizes the
//! choice across data-parallel ranks via one of four algorithms selected
//! by `DEEPINFER_MTP_DP_SYNC_ALGORITHM = disable | auto (default) |
//! simple | complex` (auto maps to `disable` at the consumer, mirroring
//! the upstream scheduler constructor).
//!
//! The pure pieces ported here:
//! * [`VarlenPlanner::schedule`] — the local throughput search (benefit
//!   over cost per measured bucket, infeasible buckets score 0) plus the
//!   rank-synchronization algorithms, expressed over the injected
//!   [`DpComm`] collective interface (upstream's `AllReduce`/`AllGather`
//!   template functors).
//! * [`has_draft_info`] — the pad-draft rule: an in-flight step right
//!   after a prefill step carries only placeholder drafts, not real
//!   drafts, so its speculative benefit is zero.
//! * The empty-curve rule: an empty perf curve means "verify all drafts"
//!   and disables estimation updates ([`VarlenPlanner::record_observation`]
//!   is a no-op).
//! * The `max(1, num_seqs)` placeholder so empty ranks keep a
//!   well-defined table lookup.
//!
//! Adaptations (documented per item): the collectives are injected as a
//! trait rather than NCCL/HCCL handles; the curve update blends
//! observations with a fixed EMA factor (upstream's exact estimator lives
//! behind its C++ `update_runtime` boundary, which commit `7008148` only
//! guards with the same empty-curve rule ported here).

use deepinfer_core::env::MtpDpSync;

/// One measured batch-size bucket of the speculative-decoding perf curve.
#[derive(Debug, Clone, PartialEq)]
pub struct VarlenBucket {
    /// The measured verification width (total rows: requests + drafts).
    pub target_q: usize,
    /// Cumulative accept-rate prefix products by draft position:
    /// `acc_queue[k] = P(first k+1 drafts accepted)` — descending, each
    /// entry in `[0, 1]`.
    pub acc_queue: Vec<f64>,
    /// Fixed per-step host cost (ms).
    pub baseline_ms: f64,
    /// Marginal per-graph-row cost (ms per row of the replayed graph);
    /// negative slopes are floored at zero when used.
    pub slope_ms: f64,
    /// Fixed sampler cost (ms).
    pub sampler_ms: f64,
}

/// Collective interface the DP-sync algorithms run over — the Rust shape
/// of upstream's `AllReduce`/`AllGather` template functors
/// (`csrc/engine/mtp_varlen.hpp`, commit `7008148`; the scheduler provides
/// `_dp_allreduce`/`_dp_allgather`).
///
/// Implementations must be symmetric across ranks: every rank passes the
/// same-length vectors, and the post-call contents are identical on all
/// ranks (the reduced / gathered values, in rank order for
/// [`DpComm::allgather_usize`]).
pub trait DpComm {
    /// Element-wise MAX all-reduce.
    fn allreduce_max_f64(&mut self, v: &mut [f64]);
    /// Element-wise SUM all-reduce.
    fn allreduce_sum_f64(&mut self, v: &mut [f64]);
    /// All-gather: the input is this rank's contribution; after the call
    /// `v` holds every rank's contribution concatenated in rank order
    /// (a `Vec`, because the gathered output is longer than the input).
    fn allgather_usize(&mut self, v: &mut Vec<usize>);
}

/// Single-rank [`DpComm`]: every collective is the identity (there is no
/// peer to reduce with). This is what a non-distributed engine uses.
#[derive(Debug, Default, Clone, Copy)]
pub struct LocalDpComm;

impl DpComm for LocalDpComm {
    fn allreduce_max_f64(&mut self, _v: &mut [f64]) {}
    fn allreduce_sum_f64(&mut self, _v: &mut [f64]) {}
    fn allgather_usize(&mut self, _v: &mut Vec<usize>) {}
}

/// Errors of the varlen planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarlenError {
    /// Every measured bucket is narrower than the live request count —
    /// no feasible speculative width exists on this rank.
    NoFeasibleBucket,
    /// The rank-agreed graph-bucket range is empty (degenerate ladders),
    /// so the `complex` sync has no shared candidate.
    NoSharedGraphBucket {
        /// Inclusive lower bound of the agreed range.
        lo: usize,
        /// Inclusive upper bound of the agreed range.
        hi: usize,
    },
    /// A synchronized width below the live request count — mirrors
    /// upstream's `TORCH_CHECK(best_bsz >= num_seqs)` ("the chosen graph
    /// must fit every rank's request count").
    InfeasibleWidth {
        /// The synchronized width.
        best: usize,
        /// The live request count it must cover.
        num_seqs: usize,
    },
}

impl std::fmt::Display for VarlenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            VarlenError::NoFeasibleBucket => {
                write!(f, "varlen: no measured width fits the live batch")
            }
            VarlenError::NoSharedGraphBucket { lo, hi } => {
                write!(f, "varlen: empty shared graph-bucket range [{lo}, {hi}]")
            }
            VarlenError::InfeasibleWidth { best, num_seqs } => write!(
                f,
                "varlen: synchronized width {best} below live batch {num_seqs}"
            ),
        }
    }
}

impl std::error::Error for VarlenError {}

/// The pad-draft rule (upstream `MTPVarlen::schedule`, commit `7008148`):
/// `has_draft = has_draft_info || (schedule_cnt == process_cnt + 1 &&
/// prev_step_is_decode)` — an in-flight step scheduled immediately after a
/// prefill step carries only placeholder pad drafts (assigned by the ZOS
/// prefill handoff), not real drafts, so its speculative benefit is zero.
#[must_use]
pub fn has_draft_info(
    has_draft_info: bool,
    schedule_cnt: u64,
    process_cnt: u64,
    prev_step_is_decode: bool,
) -> bool {
    has_draft_info || (schedule_cnt == process_cnt + 1 && prev_step_is_decode)
}

/// Largest graph-bucket size `<= q` (or `q` itself when no ladder entry
/// fits — the degenerate no-graph ladder).
fn floor_bucket(ladder: &[usize], q: usize) -> usize {
    ladder
        .iter()
        .copied()
        .filter(|&b| b <= q)
        .max()
        .unwrap_or(q)
}

/// Smallest graph-bucket size `>= q` (or `q` itself when the ladder has no
/// entry that large).
fn round_up_bucket(ladder: &[usize], q: usize) -> usize {
    ladder
        .iter()
        .copied()
        .filter(|&b| b >= q)
        .min()
        .unwrap_or(q)
}

/// Upper median (element at index `len/2` of the sorted sequence —
/// `nth_element` semantics; for an even count this selects the upper of
/// the two middle elements).
fn upper_median(v: &mut [usize]) -> usize {
    v.sort_unstable();
    v[v.len() / 2]
}

/// The variable-length MTP planner over a measured perf curve.
#[derive(Debug, Clone)]
pub struct VarlenPlanner {
    curve: Vec<VarlenBucket>,
    graph_buckets: Vec<usize>,
    dp_sync: MtpDpSync,
}

impl VarlenPlanner {
    /// Builds a planner over `curve` (measured buckets, any order), the
    /// CUDA-graph batch-size ladder `graph_buckets` (ascending), and the
    /// `DEEPINFER_MTP_DP_SYNC_ALGORITHM` selection. `Auto` maps to
    /// `Disable` here, mirroring the upstream scheduler constructor
    /// (`mtp_dp_sync_algorithm="auto"` → `disable`).
    #[must_use]
    pub fn new(curve: Vec<VarlenBucket>, graph_buckets: Vec<usize>, dp_sync: MtpDpSync) -> Self {
        let mut curve = curve;
        curve.sort_by_key(|b| b.target_q);
        let mut graph_buckets = graph_buckets;
        graph_buckets.sort_unstable();
        let dp_sync = if dp_sync == MtpDpSync::Auto {
            MtpDpSync::Disable
        } else {
            dp_sync
        };
        VarlenPlanner {
            curve,
            graph_buckets,
            dp_sync,
        }
    }

    /// The measured curve (sorted by width).
    #[must_use]
    pub fn curve(&self) -> &[VarlenBucket] {
        &self.curve
    }

    /// Expected accepted rows for `bucket` at the live batch: one golden
    /// row per request plus the expected accepted drafts
    /// (`num_seqs * sum(acc_queue)`), capped at the bucket's full width
    /// `num_seqs + acc_queue.len()` (upstream's `local_max_q` cap).
    fn expected_rows(num_seqs: usize, bucket: &VarlenBucket, with_drafts: bool) -> f64 {
        if !with_drafts {
            // Pad drafts only: zero speculative benefit.
            return 0.0;
        }
        let sum: f64 = bucket.acc_queue.iter().sum();
        let rows = num_seqs as f64 * (1.0 + sum);
        let cap = (num_seqs + bucket.acc_queue.len()) as f64;
        rows.min(cap)
    }

    /// The local throughput search: over every measured bucket whose
    /// width fits the live batch (`target_q >= num_seqs`), score
    /// `expected / time` where `time = baseline + max(slope, 0) *
    /// graph_size + sampler` and `graph_size` is the graph-bucket floor of
    /// the bucket's width. Infeasible buckets score 0 (skipped); a
    /// non-positive time cannot be scored and is skipped; ties keep the
    /// first (narrowest) bucket.
    fn local_search(&self, num_seqs: usize, with_drafts: bool) -> Result<usize, VarlenError> {
        // Empty ranks keep a placeholder request for the table lookup
        // (upstream: `std::max(1, num_seqs)`).
        let lookup = num_seqs.max(1);
        let mut best: Option<(usize, f64)> = None;
        for bucket in &self.curve {
            if bucket.target_q < num_seqs {
                // Infeasible: the measured width cannot hold the batch.
                continue;
            }
            let local_max_q = num_seqs + bucket.acc_queue.len();
            let local_q = bucket.target_q.min(local_max_q).max(lookup);
            let graph_size = floor_bucket(&self.graph_buckets, local_q);
            let time = bucket.baseline_ms
                + bucket.slope_ms.max(0.0) * graph_size as f64
                + bucket.sampler_ms;
            if time <= 0.0 {
                // A non-positive step time cannot define benefit/cost.
                continue;
            }
            let expected = Self::expected_rows(num_seqs, bucket, with_drafts);
            let score = expected / time;
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((bucket.target_q, score));
            }
        }
        best.map(|(q, _)| q).ok_or(VarlenError::NoFeasibleBucket)
    }

    /// Picks the verification width `Q` for the current step and
    /// synchronizes it across DP ranks through `dp`.
    ///
    /// * `num_seqs` — live request count (0 keeps a placeholder lookup).
    /// * `max_width` — the model's maximum draft width (used by the
    ///   empty-curve "verify all drafts" rule).
    /// * `prev_step_is_decode` / `schedule_cnt` / `process_cnt` /
    ///   `has_draft_info` — the pad-draft rule inputs (see
    ///   [`has_draft_info`]).
    ///
    /// Returns the synchronized width, validated to cover `num_seqs`.
    ///
    /// # Errors
    /// [`VarlenError::NoFeasibleBucket`] when no measured width fits the
    /// batch, [`VarlenError::NoSharedGraphBucket`] when the `complex`
    /// sync's agreed range is empty, and
    /// [`VarlenError::InfeasibleWidth`] when a synchronized width cannot
    /// cover the batch.
    pub fn schedule<Dp: DpComm>(
        &self,
        dp: &mut Dp,
        num_seqs: usize,
        max_width: usize,
        prev_step_is_decode: bool,
        schedule_cnt: u64,
        process_cnt: u64,
        has_draft: bool,
    ) -> Result<usize, VarlenError> {
        if self.curve.is_empty() {
            // Empty curve: verify all drafts, no estimation (upstream
            // `update_runtime` guard).
            return Ok(num_seqs + max_width);
        }
        let with_drafts = has_draft_info(has_draft, schedule_cnt, process_cnt, prev_step_is_decode);
        let local_best = self.local_search(num_seqs, with_drafts)?;
        let best = match self.dp_sync {
            MtpDpSync::Disable | MtpDpSync::Auto => local_best,
            MtpDpSync::Simple => self.sync_simple(dp, local_best, num_seqs),
            MtpDpSync::Complex => self.sync_complex(dp, local_best, num_seqs, with_drafts)?,
        };
        if best < num_seqs {
            return Err(VarlenError::InfeasibleWidth { best, num_seqs });
        }
        Ok(best)
    }

    /// The `simple` sync: gather each rank's `[local_best_q, num_seqs]`
    /// pair, take the **upper median** of the ranks' local optima, clamp
    /// to `max(median, max num_seqs)` ("reserve one verified token per
    /// request on every rank"), and round up to the next graph bucket.
    fn sync_simple<Dp: DpComm>(&self, dp: &mut Dp, local_best: usize, num_seqs: usize) -> usize {
        let mut payload = vec![local_best, num_seqs];
        dp.allgather_usize(&mut payload);
        let mut locals: Vec<usize> = payload.chunks_exact(2).map(|c| c[0]).collect();
        let max_seqs = payload.chunks_exact(2).map(|c| c[1]).max().unwrap_or(1);
        let median = if locals.is_empty() {
            local_best
        } else {
            upper_median(&mut locals)
        };
        round_up_bucket(&self.graph_buckets, median.max(max_seqs))
    }

    /// The `complex` sync: MAX-reduce `[-local_best, local_best,
    /// num_seqs]` to bound the shared graph-bucket range
    /// `[max(min_local_best, max_num_seqs), max_local_best]`, then for
    /// every ladder bucket in the range SUM-reduce per-rank expected rows
    /// and MAX-reduce step times, picking the bucket maximizing
    /// summed-benefit / max-time.
    fn sync_complex<Dp: DpComm>(
        &self,
        dp: &mut Dp,
        local_best: usize,
        num_seqs: usize,
        with_drafts: bool,
    ) -> Result<usize, VarlenError> {
        let mut bounds = [
            -(local_best as f64),
            local_best as f64,
            num_seqs.max(1) as f64,
        ];
        dp.allreduce_max_f64(&mut bounds);
        let lo = (-bounds[0]).max(bounds[2]) as usize;
        let hi = bounds[1] as usize;
        let candidates: Vec<usize> = self
            .graph_buckets
            .iter()
            .copied()
            .filter(|&q| q >= lo && q <= hi)
            .collect();
        if candidates.is_empty() {
            return Err(VarlenError::NoSharedGraphBucket { lo, hi });
        }
        let mut expected: Vec<f64> = candidates
            .iter()
            .map(|&q| self.estimate_at(q, num_seqs, with_drafts).0)
            .collect();
        let mut times: Vec<f64> = candidates
            .iter()
            .map(|&q| self.estimate_at(q, num_seqs, with_drafts).1)
            .collect();
        dp.allreduce_sum_f64(&mut expected);
        dp.allreduce_max_f64(&mut times);
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..candidates.len() {
            if times[i] <= 0.0 {
                continue;
            }
            let score = expected[i] / times[i];
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        Ok(candidates[best_idx])
    }

    /// This rank's (expected rows, step time) estimate at ladder width
    /// `q`, read from the widest measured bucket that does not exceed
    /// `q` (the narrowest when `q` undercuts every measurement).
    fn estimate_at(&self, q: usize, num_seqs: usize, with_drafts: bool) -> (f64, f64) {
        let lookup = num_seqs.max(1);
        let bucket = self
            .curve
            .iter()
            .filter(|b| b.target_q <= q)
            .max_by_key(|b| b.target_q)
            .unwrap_or(&self.curve[0]);
        let expected = Self::expected_rows(num_seqs, bucket, with_drafts);
        let graph_size = floor_bucket(&self.graph_buckets, q.max(lookup));
        let time =
            bucket.baseline_ms + bucket.slope_ms.max(0.0) * graph_size as f64 + bucket.sampler_ms;
        (expected, time)
    }

    /// Blends one observation into the measured curve — the guarded
    /// `update_runtime` of the upstream planner. **No-op while the curve
    /// is empty** ("empty curve means verify all drafts and disables
    /// estimation updates", upstream commit `7008148`).
    ///
    /// `accepted_prefix[k]` is the observed cumulative accept rate of the
    /// first `k+1` drafts; missing trailing entries mean the observation
    /// never accepted that deep (rate 0). `step_ms` updates the bucket's
    /// fixed cost after subtracting the modelled graph-size share.
    /// The blend is a fixed EMA factor of 0.25 (an adaptation: upstream's
    /// exact estimator lives inside its C++ boundary; only its guard and
    /// inputs are specified).
    pub fn record_observation(&mut self, bucket: usize, accepted_prefix: &[f64], step_ms: f64) {
        if self.curve.is_empty() || bucket >= self.curve.len() {
            return;
        }
        const EMA: f64 = 0.25;
        let b = &mut self.curve[bucket];
        for (k, slot) in b.acc_queue.iter_mut().enumerate() {
            let obs = accepted_prefix.get(k).copied().unwrap_or(0.0);
            *slot = (1.0 - EMA) * *slot + EMA * obs.clamp(0.0, 1.0);
        }
        let graph_share = b.slope_ms.max(0.0) * b.target_q as f64;
        let net = (step_ms - graph_share).max(0.0);
        b.baseline_ms = (1.0 - EMA) * b.baseline_ms + EMA * net;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::prop;

    fn bucket(
        target_q: usize,
        acc: &[f64],
        baseline: f64,
        slope: f64,
        sampler: f64,
    ) -> VarlenBucket {
        VarlenBucket {
            target_q,
            acc_queue: acc.to_vec(),
            baseline_ms: baseline,
            slope_ms: slope,
            sampler_ms: sampler,
        }
    }

    /// Empty curve: verify all drafts; updates are disabled.
    #[test]
    fn empty_curve_verifies_all_and_ignores_updates() {
        let mut p = VarlenPlanner::new(vec![], vec![4, 8], MtpDpSync::Disable);
        let mut dp = LocalDpComm;
        assert_eq!(p.schedule(&mut dp, 3, 5, false, 0, 0, false).unwrap(), 8);
        p.record_observation(0, &[0.9], 1.0);
        assert!(p.curve().is_empty());
    }

    /// Hand-computed golden search: two feasible buckets, the wider one
    /// wins on benefit/cost.
    #[test]
    fn golden_search_picks_best_benefit_per_cost() {
        // num_seqs = 4.
        // A: q=6, acc=[0.5]          -> expected = 4*(1.5)=6, cap 5 -> 5;  time = 2 -> 2.5.
        // B: q=8, acc=[0.9, 0.5]     -> expected = 4*(2.4)=9.6, cap 6 -> 6; time = 2 -> 3.0.
        let p = VarlenPlanner::new(
            vec![
                bucket(6, &[0.5], 1.0, 0.0, 1.0),
                bucket(8, &[0.9, 0.5], 1.0, 0.0, 1.0),
            ],
            vec![4, 8],
            MtpDpSync::Disable,
        );
        let mut dp = LocalDpComm;
        assert_eq!(p.schedule(&mut dp, 4, 2, true, 0, 9, true).unwrap(), 8);
        // Narrow the wide bucket's acceptance so the narrow one wins.
        let p2 = VarlenPlanner::new(
            vec![
                bucket(6, &[0.5], 1.0, 0.0, 1.0),
                bucket(8, &[0.1, 0.0], 1.0, 0.0, 1.0),
            ],
            vec![4, 8],
            MtpDpSync::Disable,
        );
        assert_eq!(p2.schedule(&mut dp, 4, 2, true, 0, 9, true).unwrap(), 6);
    }

    /// The cap at `local_max_q` bounds expected rows by the bucket's full
    /// width even with absurd accept rates.
    #[test]
    fn expected_rows_capped_at_full_width() {
        let b = bucket(6, &[1.0, 1.0, 1.0, 1.0], 0.0, 0.0, 1.0);
        // 2*(1+4)=10 capped at 2+4=6.
        assert!((VarlenPlanner::expected_rows(2, &b, true) - 6.0).abs() < 1e-12);
        assert_eq!(VarlenPlanner::expected_rows(2, &b, false), 0.0);
    }

    /// Buckets narrower than the batch are infeasible; if all are, the
    /// search errors instead of guessing.
    #[test]
    fn infeasible_buckets_error_when_all_narrow() {
        let p = VarlenPlanner::new(
            vec![bucket(4, &[0.5], 1.0, 0.0, 1.0)],
            vec![4],
            MtpDpSync::Disable,
        );
        let mut dp = LocalDpComm;
        assert_eq!(
            p.schedule(&mut dp, 8, 2, true, 0, 0, true).unwrap_err(),
            VarlenError::NoFeasibleBucket
        );
        // Feasible again once the batch shrinks under the measured width.
        assert_eq!(p.schedule(&mut dp, 4, 2, true, 0, 0, true).unwrap(), 4);
    }

    /// A zero-cost step cannot define benefit/cost and is skipped.
    #[test]
    fn zero_time_bucket_is_not_scored() {
        let p = VarlenPlanner::new(
            vec![bucket(4, &[0.9], 0.0, 0.0, 0.0)],
            vec![4],
            MtpDpSync::Disable,
        );
        let mut dp = LocalDpComm;
        assert_eq!(
            p.schedule(&mut dp, 4, 2, true, 0, 0, true).unwrap_err(),
            VarlenError::NoFeasibleBucket
        );
    }

    /// Pad-draft steps (no real drafts) zero the speculative benefit, so
    /// the search keeps the narrowest feasible width.
    #[test]
    fn pad_drafts_zero_the_benefit() {
        let p = VarlenPlanner::new(
            vec![
                bucket(4, &[0.9], 1.0, 0.0, 1.0),
                bucket(8, &[0.9, 0.8], 1.0, 0.0, 1.0),
            ],
            vec![4, 8],
            MtpDpSync::Disable,
        );
        let mut dp = LocalDpComm;
        // schedule_cnt != process_cnt + 1 and no draft info -> pads only.
        assert_eq!(p.schedule(&mut dp, 4, 2, false, 5, 5, false).unwrap(), 4);
        // The in-flight step right after a prefill step also pads.
        assert_eq!(p.schedule(&mut dp, 4, 2, false, 6, 5, false).unwrap(), 4);
        // ... unless the rank carries real draft info.
        assert_eq!(p.schedule(&mut dp, 4, 2, false, 6, 5, true).unwrap(), 8);
    }

    /// The pad-draft rule matrix.
    #[test]
    fn has_draft_rule_matrix() {
        // Real draft info always wins.
        assert!(has_draft_info(true, 0, 9, false));
        assert!(has_draft_info(true, 5, 5, false));
        // An in-flight step right after a decode step carries real drafts.
        assert!(has_draft_info(false, 6, 5, true));
        // An in-flight step right after a prefill step carries only pads.
        assert!(!has_draft_info(false, 6, 5, false));
        // Not the in-flight successor step: no drafts either way.
        assert!(!has_draft_info(false, 5, 5, true));
        assert!(!has_draft_info(false, 7, 5, true));
    }

    /// Scripted multi-rank comm: canned collective results, consumed in
    /// the exact order the algorithms call them.
    struct MockComm {
        gather: Vec<usize>,
        max: std::collections::VecDeque<Vec<f64>>,
        sum: std::collections::VecDeque<Vec<f64>>,
    }

    impl DpComm for MockComm {
        fn allreduce_max_f64(&mut self, v: &mut [f64]) {
            let r = self.max.pop_front().expect("unexpected max call");
            assert_eq!(r.len(), v.len(), "max arity");
            v.copy_from_slice(&r);
        }
        fn allreduce_sum_f64(&mut self, v: &mut [f64]) {
            let r = self.sum.pop_front().expect("unexpected sum call");
            assert_eq!(r.len(), v.len(), "sum arity");
            v.copy_from_slice(&r);
        }
        fn allgather_usize(&mut self, v: &mut Vec<usize>) {
            let g = std::mem::take(&mut self.gather);
            assert_eq!(v.len(), 2, "gather contribution arity");
            assert!(!g.is_empty() && g.len() % 2 == 0, "gathered payload shape");
            *v = g;
        }
    }

    /// `simple`: upper median of the local optima, clamped by the largest
    /// request count, rounded up to the next graph bucket.
    #[test]
    fn simple_sync_median_floor_and_round_up() {
        // Three ranks: locals [8, 6, 10], num_seqs [4, 4, 4] -> gathered
        // pairs in rank order; upper median of [6, 8, 10] = 8; floor 8.
        let p = VarlenPlanner::new(
            vec![bucket(6, &[0.9], 1.0, 0.0, 1.0)],
            vec![4, 8, 16],
            MtpDpSync::Simple,
        );
        let mut dp = MockComm {
            gather: vec![8, 4, 6, 4, 10, 4],
            max: Default::default(),
            sum: Default::default(),
        };
        assert_eq!(p.schedule(&mut dp, 4, 2, true, 0, 0, true).unwrap(), 8);

        // A rank holding 9 live requests lifts the floor: max(8, 9) = 9
        // -> round up to 16.
        let p2 = VarlenPlanner::new(
            vec![bucket(6, &[0.9], 1.0, 0.0, 1.0)],
            vec![4, 8, 16],
            MtpDpSync::Simple,
        );
        let mut dp2 = MockComm {
            gather: vec![8, 4, 6, 9, 10, 4],
            max: Default::default(),
            sum: Default::default(),
        };
        assert_eq!(p2.schedule(&mut dp2, 4, 2, true, 0, 0, true).unwrap(), 16);
    }

    /// `complex`: bounds from the MAX-reduce, candidates from the shared
    /// ladder, argmax of summed-benefit / max-time.
    #[test]
    fn complex_sync_converges_on_shared_argmax() {
        // Local view: one measured bucket at q=8 (time 2 ms).
        let p = VarlenPlanner::new(
            vec![bucket(8, &[0.9, 0.5], 1.0, 0.0, 1.0)],
            vec![4, 8, 16],
            MtpDpSync::Complex,
        );
        // Ranks' locals [8, 6, 10], num_seqs [4, 4, 4]:
        // bounds = [-6, 10, 4] -> range [max(6, 4), 10] = [6, 10] ->
        // candidates [8]. Sum expected = 3 ranks * (4*(1+1.4) capped 6)
        // = 18; max time = 2.
        let mut dp = MockComm {
            gather: vec![],
            max: Default::default(),
            sum: Default::default(),
        };
        dp.max.push_back(vec![-6.0, 10.0, 4.0]);
        dp.max.push_back(vec![2.0]);
        dp.sum.push_back(vec![18.0]);
        assert_eq!(p.schedule(&mut dp, 4, 2, true, 0, 0, true).unwrap(), 8);
    }

    /// `Auto` maps to `Disable` (the upstream scheduler constructor's
    /// default) and `LocalDpComm` is the identity.
    #[test]
    fn auto_maps_to_disable_and_local_comm_is_identity() {
        let p = VarlenPlanner::new(
            vec![bucket(8, &[0.9, 0.5], 1.0, 0.0, 1.0)],
            vec![4, 8],
            MtpDpSync::Auto,
        );
        let mut dp = LocalDpComm;
        assert_eq!(p.schedule(&mut dp, 4, 2, true, 0, 0, true).unwrap(), 8);
    }

    /// Curve updates are guarded by the empty-curve rule and blend in the
    /// observed prefix.
    #[test]
    fn record_observation_blends_under_guard() {
        let mut p = VarlenPlanner::new(
            vec![bucket(8, &[0.8, 0.6], 1.0, 0.0, 1.0)],
            vec![8],
            MtpDpSync::Disable,
        );
        // Out-of-range bucket: no-op.
        p.record_observation(7, &[0.0], 5.0);
        assert_eq!(p.curve()[0].acc_queue, vec![0.8, 0.6]);
        // Missing trailing entries count as rate 0.
        p.record_observation(0, &[0.6], 2.0);
        let b = &p.curve()[0];
        assert!((b.acc_queue[0] - 0.75).abs() < 1e-12);
        assert!((b.acc_queue[1] - 0.45).abs() < 1e-12);
        // net time = max(0, 2 - 0*8) = 2 -> baseline 0.75*1 + 0.25*2 = 1.25.
        assert!((b.baseline_ms - 1.25).abs() < 1e-12);
    }

    /// Property: for random curves and batches, the chosen width covers
    /// the batch and never exceeds the widest measured bucket.
    #[test]
    fn property_width_stays_feasible() {
        prop("mtp-varlen-width-feasible", 0x4A21C, 120, |_, rng| {
            let num_seqs = rng.uniform_usize(1, 6);
            let n_buckets = rng.uniform_usize(1, 4);
            let mut curve = Vec::new();
            for _ in 0..n_buckets {
                let q = rng.uniform_usize(1, 12);
                let acc: Vec<f64> = (0..rng.uniform_usize(0, 3))
                    .map(|_| rng.next_f64().clamp(0.0, 1.0))
                    .collect();
                curve.push(bucket(
                    q,
                    &acc,
                    0.5 + rng.next_f64(),
                    rng.next_f64(),
                    0.5 + rng.next_f64(),
                ));
            }
            let widest = curve.iter().map(|b| b.target_q).max().unwrap();
            let p = VarlenPlanner::new(curve.clone(), vec![], MtpDpSync::Disable);
            let mut dp = LocalDpComm;
            match p.schedule(&mut dp, num_seqs, 5, true, 0, 0, true) {
                Ok(q) => {
                    assert!(q >= num_seqs, "q {q} < num_seqs {num_seqs}");
                    assert!(q <= widest, "q {q} > widest {widest}");
                    assert!(curve.iter().any(|b| b.target_q == q), "q {q} unmeasured");
                }
                Err(VarlenError::NoFeasibleBucket) => {
                    assert!(curve.iter().all(|b| b.target_q < num_seqs));
                }
                Err(e) => panic!("unexpected error {e}"),
            }
            Ok(())
        });
    }
}
