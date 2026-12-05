//! The CUDA/HIP graph bucket planner: the SGLang-style "breakable prefill graph" shape table. A handful of captured graphs — one per bucket — covers every prefill chunk length: a request of length `s` runs on the smallest bucket `>= s` with the tail masked (the kernels already take per-slot geometry from device cells, so the padding is free), which is what makes prefill graph capture amortize across arbitrary request lengths.

use deepinfer_core::{ensure, Result};

/// The prefill capture buckets, ascending (SGLang's default shape set: 512-token granularity up to the 8192 chunk bound; the smallest requests capture at 512).
pub const BUCKETS: [usize; 5] = [512, 1024, 2048, 4096, 8192];

/// The largest supported capture bucket (== the serve chunk bound).
pub const MAX_BUCKET: usize = BUCKETS[BUCKETS.len() - 1];

/// Returns the capture bucket for a prefill chunk of `s` tokens: the smallest bucket `>= s`, or the largest bucket with the remainder running on the eager path when `s` exceeds the table.
///
/// # Errors
/// [`Error::InvalidArgument`] when `s` is zero.
pub fn bucket_for(s: usize) -> Result<usize> {
    ensure!(s >= 1, InvalidArgument, "prefill bucket lookup requires s >= 1, got {s}");
    for &b in &BUCKETS {
        if s <= b {
            return Ok(b);
        }
    }
    Ok(MAX_BUCKET)
}

/// Splits a prefill of `total` tokens into `(tokens, bucket)` capture groups: whole buckets plus a padded tail bucket. A prefill of 10_000 tokens plans as `[(8192, 8192), (1808, 2048)]` — one full-bucket capture plus the 1808-token remainder padded into the 2048 capture. The captured buckets replay bit identically to eager execution (same kernels, same geometry cells — the padded rows are masked).
///
/// # Errors
/// [`Error::InvalidArgument`] when `total` is zero.
pub fn plan_prefill(total: usize) -> Result<Vec<(usize, usize)>> {
    ensure!(total >= 1, InvalidArgument, "prefill plan requires total >= 1, got {total}");
    let mut out = Vec::new();
    let mut rest = total;
    while rest > MAX_BUCKET {
        out.push((MAX_BUCKET, MAX_BUCKET));
        rest -= MAX_BUCKET;
    }
    if rest > 0 {
        let b = bucket_for(rest)?;
        out.push((rest, b));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_ascending_and_cover_small_requests() {
        assert_eq!(bucket_for(1).unwrap(), 512);
        assert_eq!(bucket_for(512).unwrap(), 512);
        assert_eq!(bucket_for(513).unwrap(), 1024);
        assert_eq!(bucket_for(8192).unwrap(), 8192);
        assert_eq!(bucket_for(100_000).unwrap(), MAX_BUCKET);
        assert!(bucket_for(0).is_err());
        for w in BUCKETS.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn prefill_plan_splits_large_prefills() {
        let p = plan_prefill(10_000).unwrap();
        assert_eq!(p, vec![(8192, 8192), (1808, 2048)]);
        let p = plan_prefill(8192).unwrap();
        assert_eq!(p, vec![(8192, 8192)]);
        let p = plan_prefill(300).unwrap();
        assert_eq!(p, vec![(300, 512)]);
        let p = plan_prefill(900).unwrap();
        assert_eq!(p, vec![(900, 1024)]);
        assert!(plan_prefill(0).is_err());
    }
}
