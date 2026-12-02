//! `DEEPINFER_*` environment configuration, mirroring the environment
//! contract of the upstream DeepInfer release:
//!
//! | Variable | Meaning | Default |
//! |---|---|---|
//! | `DEEPINFER_ACCELERATOR` | `nvidia` / `ascend` / `cpu` | `cpu` |
//! | `DEEPINFER_HF_MODEL_DIR` | Local checkpoint directory | HF cache |
//! | `DEEPINFER_ENABLE_MTP_VARLEN` | `1` enables varlen MTP batches | `0` |
//! | `DEEPINFER_USE_NEXTN_DECODE` | Max MTP draft length (`0` disables) | `5` |
//! | `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `full` / `compact` | `full` |
//! | `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | Bounded-replay suffix length | `140` |
//! | `DEEPINFER_BATCH_INVARIANT` | `1` enables batch-invariant inference | `0` |
//! | `DEEPINFER_KV_BLOCK_ALLOCATOR` | `freelist` / `buddy` | `freelist` |
//! | `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | Overlap schedule(N+1) with step(N) | `1` |
//! | `DEEPINFER_MTP_DP_SYNC_ALGORITHM` | `disable` / `auto` / `simple` / `complex` | `auto` |
//! | `DEEPINFER_MAX_BACKTRACKING_TOKENS` | Business rollback token limit | `0` |
//! | `DEEPINFER_MAX_TOP_LOGPROBS` | Static top-logprob capacity (0 disables) | `1024` |
//!
//! Parsing is total and panic-free: invalid values fall back to defaults
//! and are reported through [`EnvReport::warnings`] so callers can log them.
//! (Upstream raises `ValueError` on invalid booleans; our panic-free input
//! contract keeps the same strict acceptance set but reports instead of
//! panicking — documented divergence.)
//!
//! Booleans are parsed strictly, mirroring upstream commit `5537415`
//! ("validate boolean environment variables with strict parsing"): exactly
//! `1`/`true` (true) and `0`/`false`/empty (false), case-insensitive.
//! Historically accepted spellings such as `yes`, `no`, `on`, `off` are now
//! rejected.

use std::path::PathBuf;

/// Accelerator backend selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Accelerator {
    /// NVIDIA GPUs (SM100 class in upstream DeepInfer).
    Nvidia,
    /// Huawei Ascend NPUs (950 class).
    Ascend,
    /// Portable CPU reference (this implementation).
    #[default]
    Cpu,
}

impl Accelerator {
    /// Parses the `DEEPINFER_ACCELERATOR` value.
    pub fn parse(s: &str) -> Option<Accelerator> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvidia" | "cuda" => Some(Accelerator::Nvidia),
            "ascend" | "npu" => Some(Accelerator::Ascend),
            "cpu" => Some(Accelerator::Cpu),
            _ => None,
        }
    }
}

/// YOCO decoder prefill truncation mode (`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YocoTruncationMode {
    /// Process the full prompt through the decoder half.
    #[default]
    Full,
    /// "compact": replay only a bounded suffix (V4.1 default behaviour).
    Compact,
}

impl YocoTruncationMode {
    /// Parses the env value.
    pub fn parse(s: &str) -> Option<YocoTruncationMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Some(YocoTruncationMode::Full),
            "compact" => Some(YocoTruncationMode::Compact),
            _ => None,
        }
    }
}

/// KV block allocator policy (`DEEPINFER_KV_BLOCK_ALLOCATOR`), mirroring
/// upstream commit `7008148`: the block manager factors its allocation
/// policy behind [`crate::env`] selection — a plain intrusive FIFO
/// free-list (default) or a buddy allocator that keeps block tables
/// physically contiguous (chunked prefill / preemption-recompute friendly).
/// State slots always use the freelist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvBlockAllocator {
    /// Intrusive FIFO free-list (upstream `freelist`).
    #[default]
    Freelist,
    /// Power-of-two buddy allocator (upstream `buddy`).
    Buddy,
}

impl KvBlockAllocator {
    /// Parses the env value.
    pub fn parse(s: &str) -> Option<KvBlockAllocator> {
        match s.trim().to_ascii_lowercase().as_str() {
            "freelist" => Some(KvBlockAllocator::Freelist),
            "buddy" => Some(KvBlockAllocator::Buddy),
            _ => None,
        }
    }
}

/// MTP varlen data-parallel draft-width synchronization algorithm
/// (`DEEPINFER_MTP_DP_SYNC_ALGORITHM`), mirroring upstream commit
/// `7008148` (csrc/engine/mtp_varlen.hpp): how ranks agree on the
/// speculative width `Q` when the perf curve admits several buckets.
///
/// `auto` defers to the consumer (upstream's scheduler maps it to
/// `disable` unless the engine opts in).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MtpDpSync {
    /// Each rank keeps its local optimum (upstream `auto`→`disable`).
    Disable,
    /// Consumer decides (upstream default).
    #[default]
    Auto,
    /// Upper-median of the ranks' local optima, clamped to the request
    /// floor and rounded up to the next graph bucket.
    Simple,
    /// Max-rank coordination: sum benefits / max times over the graph
    /// bucket range shared by all ranks.
    Complex,
}

impl MtpDpSync {
    /// Parses the env value.
    pub fn parse(s: &str) -> Option<MtpDpSync> {
        match s.trim().to_ascii_lowercase().as_str() {
            "disable" => Some(MtpDpSync::Disable),
            "auto" => Some(MtpDpSync::Auto),
            "simple" => Some(MtpDpSync::Simple),
            "complex" => Some(MtpDpSync::Complex),
            _ => None,
        }
    }
}

/// Strict boolean parsing, mirroring upstream commit `5537415`
/// (`environ.py::_bool`): exactly `1`/`true` (true) and `0`/`false`/empty
/// (false), case-insensitive; every other spelling is rejected (`None`).
///
/// The historical permissive set (`yes`, `no`, `on`, `off`) is deliberately
/// no longer accepted — upstream found unknown strings silently parsed as
/// `true`, which is the dangerous direction.
pub fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Some(true),
        "0" | "false" | "" => Some(false),
        _ => None,
    }
}

/// Parsed environment configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Env {
    /// `DEEPINFER_ACCELERATOR`
    pub accelerator: Accelerator,
    /// `DEEPINFER_HF_MODEL_DIR` — local model directory override.
    pub hf_model_dir: Option<PathBuf>,
    /// `DEEPINFER_ENABLE_MTP_VARLEN`
    pub enable_mtp_varlen: bool,
    /// `DEEPINFER_USE_NEXTN_DECODE` (max draft length, `0` disables; V4.1 default 5).
    pub use_nextn_decode: usize,
    /// `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE`
    pub yoco_prefill_truncation_mode: YocoTruncationMode,
    /// `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` (V4.1 default 140).
    pub yoco_prefill_keep_tokens: usize,
    /// `DEEPINFER_BATCH_INVARIANT`
    pub batch_invariant: bool,
    /// `DEEPINFER_KV_BLOCK_ALLOCATOR` (upstream `7008148`).
    pub kv_block_allocator: KvBlockAllocator,
    /// `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` (upstream `7008148`; default on,
    /// matching upstream's NORMAL/COMPLETION engine defaults).
    pub zero_overhead_scheduling: bool,
    /// `DEEPINFER_MTP_DP_SYNC_ALGORITHM` (upstream `7008148`).
    pub mtp_dp_sync_algorithm: MtpDpSync,
    /// `DEEPINFER_MAX_BACKTRACKING_TOKENS` — the pure *business* rollback
    /// limit; the runtime reserve is `max(env, 3*nextn + 1)` when MTP is
    /// enabled (upstream `7008148`, `cache_engine.py`).
    pub max_backtracking_tokens: usize,
    /// `DEEPINFER_MAX_TOP_LOGPROBS` — static sampler top-logprob capacity
    /// (upstream `7008148`; 0 disables; rounded up to a multiple of 8).
    pub max_top_logprobs: usize,
}

impl Default for Env {
    fn default() -> Env {
        Env {
            accelerator: Accelerator::Cpu,
            hf_model_dir: None,
            enable_mtp_varlen: false,
            use_nextn_decode: 5,
            yoco_prefill_truncation_mode: YocoTruncationMode::Full,
            yoco_prefill_keep_tokens: 140,
            batch_invariant: false,
            kv_block_allocator: KvBlockAllocator::Freelist,
            zero_overhead_scheduling: true,
            mtp_dp_sync_algorithm: MtpDpSync::Auto,
            max_backtracking_tokens: 0,
            max_top_logprobs: 1024,
        }
    }
}

/// Result of reading the environment: the config plus any warnings
/// produced by invalid values.
#[derive(Debug, Clone, Default)]
pub struct EnvReport {
    /// Parsed configuration.
    pub env: Env,
    /// Human-readable warnings for invalid values.
    pub warnings: Vec<String>,
}

fn parse_flag(name: &str, raw: &str, warnings: &mut Vec<String>) -> Option<bool> {
    match parse_bool(raw) {
        Some(b) => Some(b),
        None => {
            warnings.push(format!(
                "ignoring invalid boolean for {name}: {raw:?} (expected one of '0', '1', 'false', 'true' (case-insensitive))"
            ));
            None
        }
    }
}

impl Env {
    /// Reads all `DEEPINFER_*` variables from the process environment.
    pub fn from_env() -> EnvReport {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// Testable variant: values come from `lookup` instead of the real
    /// environment.
    pub fn from_lookup<F>(mut lookup: F) -> EnvReport
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut env = Env::default();
        let mut warnings = Vec::new();

        if let Some(v) = lookup("DEEPINFER_ACCELERATOR") {
            match Accelerator::parse(&v) {
                Some(a) => env.accelerator = a,
                None => warnings.push(format!(
                    "ignoring invalid DEEPINFER_ACCELERATOR={v:?} (expected nvidia/ascend/cpu)"
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_HF_MODEL_DIR") {
            let t = v.trim();
            if !t.is_empty() {
                env.hf_model_dir = Some(PathBuf::from(t));
            }
        }
        if let Some(v) = lookup("DEEPINFER_ENABLE_MTP_VARLEN") {
            if let Some(b) = parse_flag("DEEPINFER_ENABLE_MTP_VARLEN", &v, &mut warnings) {
                env.enable_mtp_varlen = b;
            }
        }
        if let Some(v) = lookup("DEEPINFER_USE_NEXTN_DECODE") {
            match v.trim().parse::<usize>() {
                Ok(n) if (0..=64).contains(&n) => env.use_nextn_decode = n,
                Ok(n) => warnings.push(format!(
                    "DEEPINFER_USE_NEXTN_DECODE={n} outside [0, 64]; keeping default {}",
                    env.use_nextn_decode
                )),
                Err(_) => warnings.push(format!(
                    "ignoring invalid DEEPINFER_USE_NEXTN_DECODE={v:?} (expected integer)"
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE") {
            match YocoTruncationMode::parse(&v) {
                Some(m) => env.yoco_prefill_truncation_mode = m,
                None => warnings.push(format!(
                    "ignoring invalid DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE={v:?} (expected full/compact)"
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS") {
            match v.trim().parse::<usize>() {
                Ok(n) if (1..=1 << 20).contains(&n) => env.yoco_prefill_keep_tokens = n,
                other => warnings.push(format!(
                    "ignoring invalid DEEPINFER_YOCO_PREFILL_KEEP_TOKENS (got {other:?}); keeping default {}",
                    env.yoco_prefill_keep_tokens
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_BATCH_INVARIANT") {
            if let Some(b) = parse_flag("DEEPINFER_BATCH_INVARIANT", &v, &mut warnings) {
                env.batch_invariant = b;
            }
        }
        if let Some(v) = lookup("DEEPINFER_KV_BLOCK_ALLOCATOR") {
            match KvBlockAllocator::parse(&v) {
                Some(a) => env.kv_block_allocator = a,
                None => warnings.push(format!(
                    "ignoring invalid DEEPINFER_KV_BLOCK_ALLOCATOR={v:?} (expected freelist/buddy)"
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_ZERO_OVERHEAD_SCHEDULING") {
            if let Some(b) = parse_flag("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", &v, &mut warnings) {
                env.zero_overhead_scheduling = b;
            }
        }
        if let Some(v) = lookup("DEEPINFER_MTP_DP_SYNC_ALGORITHM") {
            match MtpDpSync::parse(&v) {
                Some(a) => env.mtp_dp_sync_algorithm = a,
                None => warnings.push(format!(
                    "ignoring invalid DEEPINFER_MTP_DP_SYNC_ALGORITHM={v:?} (expected disable/auto/simple/complex)"
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_MAX_BACKTRACKING_TOKENS") {
            match v.trim().parse::<usize>() {
                Ok(n) if n <= 1 << 20 => env.max_backtracking_tokens = n,
                other => warnings.push(format!(
                    "ignoring invalid DEEPINFER_MAX_BACKTRACKING_TOKENS (got {other:?}); keeping default {}",
                    env.max_backtracking_tokens
                )),
            }
        }
        if let Some(v) = lookup("DEEPINFER_MAX_TOP_LOGPROBS") {
            match v.trim().parse::<usize>() {
                // Upstream rounds the capacity up to a multiple of 8 (0 stays 0
                // = disabled).
                Ok(n) if n <= 1 << 20 => env.max_top_logprobs = n.div_ceil(8) * 8,
                other => warnings.push(format!(
                    "ignoring invalid DEEPINFER_MAX_TOP_LOGPROBS (got {other:?}); keeping default {}",
                    env.max_top_logprobs
                )),
            }
        }

        EnvReport { env, warnings }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(map: &'a [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            map.iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn defaults_when_unset() {
        let r = Env::from_lookup(|_| None);
        assert_eq!(r.env, Env::default());
        assert!(r.warnings.is_empty());
    }

    #[test]
    fn reads_all_vars() {
        let r = Env::from_lookup(lookup(&[
            ("DEEPINFER_ACCELERATOR", "nvidia"),
            ("DEEPINFER_HF_MODEL_DIR", "/models/v4.1"),
            ("DEEPINFER_ENABLE_MTP_VARLEN", "1"),
            ("DEEPINFER_USE_NEXTN_DECODE", "3"),
            ("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "compact"),
            ("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140"),
            ("DEEPINFER_BATCH_INVARIANT", "1"),
            ("DEEPINFER_KV_BLOCK_ALLOCATOR", "buddy"),
            ("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "false"),
            ("DEEPINFER_MTP_DP_SYNC_ALGORITHM", "complex"),
            ("DEEPINFER_MAX_BACKTRACKING_TOKENS", "20"),
            ("DEEPINFER_MAX_TOP_LOGPROBS", "2048"),
        ]));
        assert_eq!(r.env.accelerator, Accelerator::Nvidia);
        assert_eq!(
            r.env.hf_model_dir.as_deref(),
            Some(std::path::Path::new("/models/v4.1"))
        );
        assert!(r.env.enable_mtp_varlen);
        assert_eq!(r.env.use_nextn_decode, 3);
        assert_eq!(
            r.env.yoco_prefill_truncation_mode,
            YocoTruncationMode::Compact
        );
        assert_eq!(r.env.yoco_prefill_keep_tokens, 140);
        assert!(r.env.batch_invariant);
        assert_eq!(r.env.kv_block_allocator, KvBlockAllocator::Buddy);
        assert!(!r.env.zero_overhead_scheduling);
        assert_eq!(r.env.mtp_dp_sync_algorithm, MtpDpSync::Complex);
        assert_eq!(r.env.max_backtracking_tokens, 20);
        assert_eq!(r.env.max_top_logprobs, 2048);
        assert!(r.warnings.is_empty());
    }

    #[test]
    fn invalid_values_warn_not_panic() {
        let r = Env::from_lookup(lookup(&[
            ("DEEPINFER_ACCELERATOR", "gpu"),
            ("DEEPINFER_USE_NEXTN_DECODE", "many"),
            ("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "aggressive"),
            ("DEEPINFER_BATCH_INVARIANT", "maybe"),
            ("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "-5"),
        ]));
        assert_eq!(r.env, Env::default());
        assert_eq!(r.warnings.len(), 5, "{:?}", r.warnings);
    }

    /// Upstream `5537415`: exactly `1`/`true` and `0`/`false`/empty are
    /// booleans; anything else is an error.
    #[test]
    fn strict_bool_acceptance_set() {
        for raw in ["1", "true", "TRUE", "True", " 1 "] {
            assert_eq!(parse_bool(raw), Some(true), "{raw:?}");
        }
        for raw in ["0", "false", "FALSE", "False", ""] {
            assert_eq!(parse_bool(raw), Some(false), "{raw:?}");
        }
        for raw in [
            "yes", "no", "on", "off", "2", "-1", "maybe", "y", "n", "tr ue", "01",
        ] {
            assert_eq!(parse_bool(raw), None, "{raw:?}");
        }
    }

    /// The strict rejection flows into warnings for every boolean knob.
    #[test]
    fn rejected_bool_spelling_warns() {
        for var in [
            "DEEPINFER_ENABLE_MTP_VARLEN",
            "DEEPINFER_BATCH_INVARIANT",
            "DEEPINFER_ZERO_OVERHEAD_SCHEDULING",
        ] {
            let r = Env::from_lookup(lookup(&[(var, "on")]));
            assert!(r.warnings.len() == 1, "{}: {:?}", var, r.warnings);
            assert!(r.warnings[0].contains(var), "{}: {:?}", var, r.warnings);
            assert!(
                r.warnings[0].contains("case-insensitive"),
                "{}: {:?}",
                var,
                r.warnings
            );
        }
    }

    #[test]
    fn new_knob_defaults_match_upstream() {
        let env = Env::default();
        assert_eq!(env.kv_block_allocator, KvBlockAllocator::Freelist);
        assert!(env.zero_overhead_scheduling);
        assert_eq!(env.mtp_dp_sync_algorithm, MtpDpSync::Auto);
        assert_eq!(env.max_backtracking_tokens, 0);
        assert_eq!(env.max_top_logprobs, 1024);
    }

    #[test]
    fn invalid_new_knobs_warn_and_keep_defaults() {
        let r = Env::from_lookup(lookup(&[
            ("DEEPINFER_KV_BLOCK_ALLOCATOR", "slab"),
            ("DEEPINFER_MTP_DP_SYNC_ALGORITHM", "quorum"),
            ("DEEPINFER_MAX_BACKTRACKING_TOKENS", "soon"),
            ("DEEPINFER_MAX_TOP_LOGPROBS", "-8"),
        ]));
        assert_eq!(
            r.env.kv_block_allocator,
            Env::default().kv_block_allocator
        );
        assert_eq!(
            r.env.mtp_dp_sync_algorithm,
            Env::default().mtp_dp_sync_algorithm
        );
        assert_eq!(
            r.env.max_backtracking_tokens,
            Env::default().max_backtracking_tokens
        );
        assert_eq!(r.env.max_top_logprobs, Env::default().max_top_logprobs);
        assert_eq!(r.warnings.len(), 4, "{:?}", r.warnings);
    }

    /// Upstream rounds the top-logprob capacity up to a multiple of 8;
    /// 0 stays 0 (disabled).
    #[test]
    fn top_logprobs_round_up_to_multiple_of_8() {
        let cases: &[(&str, usize)] = &[
            ("0", 0),
            ("1", 8),
            ("8", 8),
            ("100", 104),
            ("1023", 1024),
            ("1025", 1032),
        ];
        for (raw, want) in cases {
            let r = Env::from_lookup(lookup(&[("DEEPINFER_MAX_TOP_LOGPROBS", raw)]));
            assert_eq!(r.env.max_top_logprobs, *want, "{raw}");
        }
    }

    /// Upstream `7008148`: `DEEPINFER_USE_NEXTN_DECODE=0` disables MTP
    /// (range `[0, max_nextn]`); our mirror keeps the [0, 64] window.
    #[test]
    fn nextn_zero_disables() {
        let r = Env::from_lookup(lookup(&[("DEEPINFER_USE_NEXTN_DECODE", "0")]));
        assert_eq!(r.env.use_nextn_decode, 0);
        assert!(r.warnings.is_empty());
    }
}
