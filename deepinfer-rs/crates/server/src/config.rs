//! Server configuration: JSON file, `DEEPINFER_SERVER_*` environment
//! overrides, and programmatic defaults — plus validation so a bad
//! config fails at startup, not mid-request.

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};

/// Tessera backend proxy configuration (the "any model" leg of the
/// tessera bridge — see `docs/TESSERA.md` and the
/// `deepinfer-tessera` crate): when set, the server spawns a managed
/// `tessera-serve` sidecar and proxies generation requests to it,
/// either for every request (`route_all`) or for requests whose
/// `model` field names the sidecar's model.
#[derive(Debug, Clone, PartialEq)]
pub struct TesseraConfig {
    /// The `tessera-serve` binary (PATH is used when bare).
    pub binary: String,
    /// The model the sidecar serves: a tessera recipe id
    /// (`qwen3-0.6b`), an `hf:<owner>/<name>` spec, or a checkpoint
    /// directory path.
    pub model: String,
    /// Route **every** generation request to the sidecar (benchmarks,
    /// foreign-model-only deployments); `false` routes by the
    /// request's `model` field only.
    pub route_all: bool,
    /// Fixed sidecar port; `None` probes a free loopback port.
    pub port: Option<u16>,
    /// How long to wait for the sidecar's `/health` after spawn.
    pub ready_timeout_secs: u64,
}

impl Default for TesseraConfig {
    fn default() -> Self {
        TesseraConfig {
            binary: "tessera-serve".to_string(),
            model: String::new(),
            route_all: false,
            port: None,
            ready_timeout_secs: 120,
        }
    }
}

impl TesseraConfig {
    /// Parses the `tessera` config object.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed values or unknown
    /// keys.
    pub fn from_json(json: &Json) -> Result<TesseraConfig> {
        let Json::Obj(pairs) = json else {
            return Err(Error::invalid("tessera config must be an object"));
        };
        let mut cfg = TesseraConfig::default();
        for (key, val) in pairs {
            match key.as_str() {
                "binary" => cfg.binary = str_val(val, "tessera.binary")?.to_string(),
                "model" => cfg.model = str_val(val, "tessera.model")?.to_string(),
                "route_all" => cfg.route_all = bool_val(val, "tessera.route_all")?,
                "port" => {
                    cfg.port = Some(u16::try_from(u64_val(val, "tessera.port")?).map_err(bad)?)
                }
                "ready_timeout_secs" => {
                    cfg.ready_timeout_secs = u64_val(val, "tessera.ready_timeout_secs")?
                }
                other => {
                    return Err(Error::invalid(format!(
                        "unknown tessera config key {other:?}"
                    )))
                }
            }
        }
        ensure!(
            !cfg.model.is_empty(),
            InvalidArgument,
            "tessera config needs a model"
        );
        ensure!(
            cfg.ready_timeout_secs >= 1,
            InvalidArgument,
            "tessera.ready_timeout_secs must be >= 1"
        );
        Ok(cfg)
    }
}

/// The speculative backends NInfer ships (`--spec`), validated so a
/// typo fails at config time instead of surfacing as a dead sidecar.
/// DFlash2 is the recommended default (their flagship; needs
/// companion drafter weights in the artifact).
pub const NINFER_SPEC_BACKENDS: &[&str] = &["mtp", "dflash", "dflash2", "dspark"];

/// The `--draft-tokens` bound (1..=32): NInfer's own serving docs cap
/// spec depth well below this, and the bound catches typo'd values
/// like `999` at config time.
pub const NINFER_MAX_DRAFT_TOKENS: u32 = 32;

/// NInfer sidecar proxy configuration (the managed native-CUDA engine
/// for RTX 5090 / DGX Spark — see `deepinfer_tessera::ninfer` and
/// `docs/ENGINES-2026.md`): when set, the server spawns a managed
/// `ninfer-serve` child serving the v3 `.ninfer` artifact and proxies
/// generation requests to it (model-matched, or `route_all`).
#[derive(Debug, Clone, PartialEq)]
pub struct NinferConfig {
    /// The `ninfer-serve` binary (PATH is used when bare).
    pub binary: String,
    /// The v3 `.ninfer` artifact path (or name under NInfer's model
    /// dir). The advertised model id defaults to its stem — the
    /// routing key.
    pub artifact: String,
    /// The public model id the sidecar advertises (`--model-id`);
    /// `None` uses the artifact stem.
    pub model_id: Option<String>,
    /// Route **every** generation request to the sidecar;
    /// `false` routes by the request's `model` field only.
    pub route_all: bool,
    /// Fixed sidecar port; `None` probes a free loopback port.
    pub port: Option<u16>,
    /// How long to wait for the sidecar's `/health` after spawn.
    pub ready_timeout_secs: u64,
    /// The speculative backend (`--spec`, one of
    /// [`NINFER_SPEC_BACKENDS`]); `None` leaves NInfer's default.
    pub spec: Option<String>,
    /// Draft tokens per step (`--draft-tokens`, 1..=
    /// [`NINFER_MAX_DRAFT_TOKENS`]); `None` leaves NInfer's default.
    pub draft_tokens: Option<u32>,
}

impl Default for NinferConfig {
    fn default() -> Self {
        NinferConfig {
            binary: "ninfer-serve".to_string(),
            artifact: String::new(),
            model_id: None,
            route_all: false,
            port: None,
            ready_timeout_secs: 120,
            spec: None,
            draft_tokens: None,
        }
    }
}

impl NinferConfig {
    /// Parses the `ninfer` config object.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed values, unknown keys,
    /// or a missing artifact.
    pub fn from_json(json: &Json) -> Result<NinferConfig> {
        let Json::Obj(pairs) = json else {
            return Err(Error::invalid("ninfer config must be an object"));
        };
        let mut cfg = NinferConfig::default();
        for (key, val) in pairs {
            match key.as_str() {
                "binary" => cfg.binary = str_val(val, "ninfer.binary")?.to_string(),
                "artifact" => cfg.artifact = str_val(val, "ninfer.artifact")?.to_string(),
                "model_id" => cfg.model_id = Some(str_val(val, "ninfer.model_id")?.to_string()),
                "route_all" => cfg.route_all = bool_val(val, "ninfer.route_all")?,
                "port" => {
                    cfg.port = Some(u16::try_from(u64_val(val, "ninfer.port")?).map_err(bad)?)
                }
                "ready_timeout_secs" => {
                    cfg.ready_timeout_secs = u64_val(val, "ninfer.ready_timeout_secs")?
                }
                "spec" => cfg.spec = Some(str_val(val, "ninfer.spec")?.to_string()),
                "draft_tokens" => {
                    cfg.draft_tokens =
                        Some(u32::try_from(u64_val(val, "ninfer.draft_tokens")?).map_err(bad)?)
                }
                other => {
                    return Err(Error::invalid(format!(
                        "unknown ninfer config key {other:?}"
                    )))
                }
            }
        }
        ensure!(
            !cfg.artifact.is_empty(),
            InvalidArgument,
            "ninfer config needs an artifact"
        );
        Ok(cfg)
    }

    /// Validates ranges and spec spellings (startup-time failure).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] listing the first violated bound.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.artifact.is_empty(),
            InvalidArgument,
            "ninfer config needs an artifact"
        );
        ensure!(
            !self.binary.is_empty(),
            InvalidArgument,
            "ninfer config needs a binary"
        );
        ensure!(
            self.ready_timeout_secs >= 1,
            InvalidArgument,
            "ninfer.ready_timeout_secs must be >= 1"
        );
        if let Some(spec) = &self.spec {
            ensure!(
                NINFER_SPEC_BACKENDS.contains(&spec.as_str()),
                InvalidArgument,
                "ninfer.spec must be one of {NINFER_SPEC_BACKENDS:?} (got {spec:?})"
            );
        }
        if let Some(draft_tokens) = self.draft_tokens {
            ensure!(
                (1..=NINFER_MAX_DRAFT_TOKENS).contains(&draft_tokens),
                InvalidArgument,
                "ninfer.draft_tokens must be 1..={NINFER_MAX_DRAFT_TOKENS} (got {draft_tokens})"
            );
        }
        Ok(())
    }
}

/// The managed `strata launch` sidecar configuration (the Strata
/// lane — see `deepinfer_strata::sidecar` and `docs/STRATA.md`):
/// when set, the server spawns the Strata Terminal's launcher
/// (`strata launch --family <f> --model <m> --yes --no-tui --port
/// <p> --output json`), waits for its OpenAI-shaped server, and
/// proxies model-matched (or `route_all`) generation requests to it —
/// every family the installed Strata knows (Qwen3.8-Flash-Next,
/// Qwen3.6-35B-A3B, Qwen4-35B-A3B, Hy4-Flash, Inkling 2 Mini,
/// Ling-3.2-Air, and whatever it adds next) becomes servable behind
/// our API, the launcher downloading and tuning the model itself.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataConfig {
    /// The `strata` binary (PATH is used when bare).
    pub binary: String,
    /// The family selector (`qwen`, `qwen36`, `qwen4`, `hy4-flash`,
    /// `inkling-2-mini`, … — whatever the installed Terminal knows).
    pub family: String,
    /// The model / pack selector (`q2_0`, `iq2_xs`, `ud-q4_k_xl`,
    /// `sq-96`, …); `None` leaves Strata's default.
    pub model: Option<String>,
    /// `--model-path`: serve files the user already has.
    pub model_path: Option<String>,
    /// Route **every** generation request to the sidecar;
    /// `false` routes by the request's `model` field only.
    pub route_all: bool,
    /// Fixed sidecar port; `None` probes a free loopback port.
    pub port: Option<u16>,
    /// `--context 32k|64k|128k`.
    pub context: Option<String>,
    /// The API key the Strata server requires (`--api-key-env`, the
    /// key riding in that env var — the launch reply never carries
    /// it).
    pub api_key: Option<String>,
    /// Extra CLI arguments (`--parallel`, `--vision`, `--drafting`,
    /// `--access`, …).
    pub extra_args: Vec<String>,
    /// How long to wait for the server's `/health` after spawn.
    pub ready_timeout_secs: u64,
}

impl Default for StrataConfig {
    fn default() -> Self {
        StrataConfig {
            binary: "strata".to_string(),
            family: String::new(),
            model: None,
            model_path: None,
            route_all: false,
            port: None,
            context: None,
            api_key: None,
            extra_args: Vec::new(),
            ready_timeout_secs: 900,
        }
    }
}

impl StrataConfig {
    /// Parses the `strata` config object.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed values or unknown
    /// keys.
    pub fn from_json(json: &deepinfer_core::json::Json) -> Result<StrataConfig> {
        use deepinfer_core::json::Json;
        let Json::Obj(pairs) = json else {
            return Err(Error::invalid("strata config must be an object"));
        };
        let mut cfg = StrataConfig::default();
        for (key, val) in pairs {
            match key.as_str() {
                "binary" => cfg.binary = str_val(val, "strata.binary")?.to_string(),
                "family" => cfg.family = str_val(val, "strata.family")?.to_string(),
                "model" => cfg.model = Some(str_val(val, "strata.model")?.to_string()),
                "model_path" => {
                    cfg.model_path = Some(str_val(val, "strata.model_path")?.to_string())
                }
                "route_all" => cfg.route_all = bool_val(val, "strata.route_all")?,
                "port" => {
                    cfg.port = Some(u16::try_from(u64_val(val, "strata.port")?).map_err(bad)?)
                }
                "context" => cfg.context = Some(str_val(val, "strata.context")?.to_string()),
                "api_key" => cfg.api_key = Some(str_val(val, "strata.api_key")?.to_string()),
                "extra_args" => {
                    let Json::Arr(list) = val else {
                        return Err(Error::invalid("strata.extra_args must be an array"));
                    };
                    for a in list {
                        match a {
                            Json::Str(s) => cfg.extra_args.push(s.clone()),
                            other => {
                                return Err(Error::invalid(format!(
                                    "strata.extra_args holds a non-string ({other:?})"
                                )))
                            }
                        }
                    }
                }
                "ready_timeout_secs" => {
                    cfg.ready_timeout_secs = u64_val(val, "strata.ready_timeout_secs")?
                }
                other => {
                    return Err(Error::invalid(format!(
                        "unknown strata config key {other:?}"
                    )))
                }
            }
        }
        Ok(cfg)
    }

    /// Validates (startup-time failure).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] listing the first violated bound.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.family.is_empty(),
            InvalidArgument,
            "strata config needs a family"
        );
        ensure!(
            !self.binary.is_empty(),
            InvalidArgument,
            "strata config needs a binary"
        );
        ensure!(
            self.ready_timeout_secs >= 1,
            InvalidArgument,
            "strata.ready_timeout_secs must be >= 1"
        );
        if let Some(context) = &self.context {
            ensure!(
                matches!(context.as_str(), "32k" | "64k" | "128k"),
                InvalidArgument,
                "strata.context must be 32k|64k|128k (got {context:?})"
            );
        }
        Ok(())
    }
}

/// Remote OpenAI-compatible endpoint attach configuration (the
/// "any running engine" route — see `deepinfer_tessera::ninfer::OpenAiCompat`
/// and `docs/ENGINES-2026.md`): when set, the server proxies
/// model-matched (or `route_all`) generation requests to an
/// already-running engine — a `vllm serve`, an `sglang launch_server`,
/// a llama.cpp `llama-server`, an ollama, or a remote tessera-serve.
/// No child process is managed on this path.
#[derive(Debug, Clone, PartialEq)]
pub struct CompatConfig {
    /// The endpoint host.
    pub host: String,
    /// The endpoint port (>= 1).
    pub port: u16,
    /// The model the endpoint serves — the routing key.
    pub model: String,
    /// Route **every** generation request to the endpoint;
    /// `false` routes by the request's `model` field only.
    pub route_all: bool,
}

impl Default for CompatConfig {
    fn default() -> Self {
        CompatConfig {
            host: "127.0.0.1".to_string(),
            port: 8000,
            model: String::new(),
            route_all: false,
        }
    }
}

impl CompatConfig {
    /// Parses the `compat` config object.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed values, unknown keys,
    /// or missing/empty `host`/`port`/`model`.
    pub fn from_json(json: &Json) -> Result<CompatConfig> {
        let Json::Obj(pairs) = json else {
            return Err(Error::invalid("compat config must be an object"));
        };
        let mut cfg = CompatConfig::default();
        let mut port_seen = false;
        for (key, val) in pairs {
            match key.as_str() {
                "host" => cfg.host = str_val(val, "compat.host")?.to_string(),
                "port" => {
                    cfg.port = u16::try_from(u64_val(val, "compat.port")?).map_err(bad)?;
                    port_seen = true;
                }
                "model" => cfg.model = str_val(val, "compat.model")?.to_string(),
                "route_all" => cfg.route_all = bool_val(val, "compat.route_all")?,
                other => {
                    return Err(Error::invalid(format!(
                        "unknown compat config key {other:?}"
                    )))
                }
            }
        }
        ensure!(port_seen, InvalidArgument, "compat config needs a port");
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates fields (startup-time failure).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an empty host/model or port 0.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.host.is_empty(),
            InvalidArgument,
            "compat config needs a host"
        );
        ensure!(self.port >= 1, InvalidArgument, "compat.port must be >= 1");
        ensure!(
            !self.model.is_empty(),
            InvalidArgument,
            "compat config needs a model"
        );
        Ok(())
    }
}

/// JSON-facing drafter choice (`"chain"`/`"block"`), mirroring
/// [`crate::engine::SpecDrafter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecDrafterChoice {
    /// The DSpark chain drafter.
    #[default]
    Chain,
    /// The DFlash block-diffusion drafter.
    Block,
}

impl SpecDrafterChoice {
    /// Parses a config value (case-insensitive).
    pub fn parse(raw: &str) -> Option<SpecDrafterChoice> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "chain" => Some(SpecDrafterChoice::Chain),
            "block" => Some(SpecDrafterChoice::Block),
            _ => None,
        }
    }
}

impl From<SpecDrafterChoice> for crate::engine::SpecDrafter {
    fn from(c: SpecDrafterChoice) -> crate::engine::SpecDrafter {
        match c {
            SpecDrafterChoice::Chain => crate::engine::SpecDrafter::Chain,
            SpecDrafterChoice::Block => crate::engine::SpecDrafter::Block,
        }
    }
}

/// Server-side limits and addresses.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    /// Bind host.
    pub host: String,
    /// Bind port.
    pub port: u16,
    /// Idle keep-alive read timeout per connection.
    pub keepalive_idle_secs: u64,
    /// Write timeout per connection.
    pub write_timeout_secs: u64,
    /// Maximum concurrent TCP connections (surplus gets `503`).
    pub max_connections: usize,
    /// Maximum request body bytes (JSON payload cap).
    pub max_body_bytes: usize,
    /// Hard per-request wall-clock cap (stream + non-stream).
    pub request_timeout_secs: u64,
    /// Cap applied to the client's `max_tokens` (OpenAI semantics:
    /// absent means the cap).
    pub max_tokens_cap: usize,
    /// Optional bearer token; when set, `/v1/*` requires it.
    pub api_key: Option<String>,
    /// Model name reported by the API.
    pub model_name: String,
    /// CORS `Access-Control-Allow-Origin` (default `*`).
    pub allow_origin: String,
    /// Scheduler knobs (continuous batching).
    pub scheduler: deepinfer_scheduler::SchedulerConfig,
    /// DSpark speculation depth for the serve path: draft tokens
    /// verified per step (0 disables speculative decoding; the default
    /// matches `DEEPINFER_USE_NEXTN_DECODE`). Ignored when the engine
    /// has no MTP weights.
    pub spec_draft_len: usize,
    /// Adapt each request's draft depth from its observed acceptance
    /// rate (the vLLM dynamic-speculative-decoding controller; see
    /// [`crate::engine::ServeTuning::spec_adaptive`]).
    pub spec_adaptive: bool,
    /// The speculative drafter: `"chain"` (DSpark MTP, default) or
    /// `"block"` (DFlash parallel drafting; engines without a block
    /// drafter keep the chain — see
    /// [`crate::engine::ServeTuning::spec_drafter`]).
    pub spec_drafter: SpecDrafterChoice,
    /// E3 (EBM rerank): score every `n > 1` choice with the sequence
    /// energy head and move the argmin-energy choice first (energies
    /// in the response as `ebm_energy`). Non-streaming requests only.
    pub ebm_rerank: bool,
    /// Prefix-cache token budget (SGLang-RadixAttention-style prompt
    /// prefix reuse): the maximum number of prompt tokens covered by
    /// live snapshots; 0 disables the feature.
    pub prefix_cache_tokens: usize,
    /// GPU device ordinal for this serving process (`None` = the first
    /// device). The multi-GPU host plane: N processes pinned to N GPUs
    /// (`DEEPINFER_SERVER_DEVICE_ORDINAL`).
    pub device_ordinal: Option<usize>,
    /// Multi-process topology tags (informational until the symmetric-EP
    /// serving plane lands — see `docs/NEXT-UPGRADES.md`); surfaced in
    /// `/health` and the Prometheus labels
    /// (`DEEPINFER_SERVER_WORLD_SIZE` / `DEEPINFER_SERVER_WORLD_RANK`).
    pub world_size: Option<usize>,
    /// This process's rank within [`ServerConfig::world_size`].
    pub world_rank: Option<usize>,
    /// P/D disaggregation role: `monolithic` (default), `prefill` or
    /// `decode` (see `docs/PD.md`).
    pub pd_role: String,
    /// Prefill role: the P/D listener address
    /// (`tcp://host:port` / `unix:///path`).
    pub pd_listen: Option<String>,
    /// Decode role: the prefill peer address to connect.
    pub pd_peer: Option<String>,
    /// Decode role: the comma-separated prefill **fleet** (multiple
    /// peers; routed least-loaded-first with re-route on failure).
    /// Takes precedence over `pd_peer` when set.
    pub pd_peers: Option<String>,
    /// Decode role: maximum prompts parked on the remote link
    /// (admission cap on top of the prefill side's own).
    pub pd_max_inflight: usize,
    /// Maximum prompt tokens per request (token-budget admission
    /// control): requests whose prompt encodes longer are rejected
    /// with a `400` before they reach the scheduler.
    pub max_prompt_tokens: usize,
    /// Tessera sidecar proxy configuration; `None` serves the native
    /// model only (see [`TesseraConfig`]).
    pub tessera: Option<TesseraConfig>,
    /// NInfer sidecar proxy configuration; `None` disables the route
    /// (see [`NinferConfig`]).
    pub ninfer: Option<NinferConfig>,
    /// Remote OpenAI-compatible endpoint attach; `None` disables the
    /// route (see [`CompatConfig`]).
    pub compat: Option<CompatConfig>,
    /// The managed `strata launch` sidecar configuration (`None`
    /// serves no Strata lane).
    pub strata: Option<StrataConfig>,
}

impl Default for ServerConfig {
    fn default() -> ServerConfig {
        ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8080,
            keepalive_idle_secs: 75,
            write_timeout_secs: 600,
            max_connections: 256,
            max_body_bytes: 4 * 1024 * 1024,
            request_timeout_secs: 300,
            max_tokens_cap: 4096,
            api_key: None,
            device_ordinal: None,
            world_size: None,
            world_rank: None,
            model_name: "deepinfer-rs".to_string(),
            allow_origin: "*".to_string(),
            scheduler: deepinfer_scheduler::SchedulerConfig {
                max_running_requests: 64,
                max_batch_tokens: 8192,
                chunked_prefill_size: 2048,
                batch_invariant: false,
                zero_overhead_scheduling: true,
            },
            spec_draft_len: 5,
            spec_adaptive: true,
            spec_drafter: SpecDrafterChoice::default(),
            ebm_rerank: false,
            prefix_cache_tokens: 4096,
            max_prompt_tokens: 32768,
            pd_role: "monolithic".to_string(),
            pd_listen: None,
            pd_peer: None,
            pd_peers: None,
            pd_max_inflight: 32,
            tessera: None,
            ninfer: None,
            compat: None,
            strata: None,
        }
    }
}

impl ServerConfig {
    /// Parses a config from a `deepinfer-server.json` document. Missing
    /// fields keep the defaults; unknown fields are an error (typo
    /// protection for production configs).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed JSON or unknown keys.
    pub fn from_json(json: &Json) -> Result<ServerConfig> {
        let mut cfg = ServerConfig::default();
        let Json::Obj(pairs) = json else {
            return Err(Error::invalid("server config must be a JSON object"));
        };
        for (key, val) in pairs {
            match key.as_str() {
                "host" => cfg.host = str_val(val, "host")?.to_string(),
                "port" => cfg.port = u16::try_from(u64_val(val, "port")?).map_err(bad)?,
                "keepalive_idle_secs" => {
                    cfg.keepalive_idle_secs = u64_val(val, "keepalive_idle_secs")?
                }
                "write_timeout_secs" => {
                    cfg.write_timeout_secs = u64_val(val, "write_timeout_secs")?
                }
                "max_connections" => {
                    cfg.max_connections =
                        usize::try_from(u64_val(val, "max_connections")?).map_err(bad)?
                }
                "max_body_bytes" => {
                    cfg.max_body_bytes =
                        usize::try_from(u64_val(val, "max_body_bytes")?).map_err(bad)?
                }
                "request_timeout_secs" => {
                    cfg.request_timeout_secs = u64_val(val, "request_timeout_secs")?
                }
                "max_tokens_cap" => {
                    cfg.max_tokens_cap =
                        usize::try_from(u64_val(val, "max_tokens_cap")?).map_err(bad)?
                }
                "api_key" => cfg.api_key = Some(str_val(val, "api_key")?.to_string()),
                "model_name" => cfg.model_name = str_val(val, "model_name")?.to_string(),
                "allow_origin" => cfg.allow_origin = str_val(val, "allow_origin")?.to_string(),
                "spec_draft_len" => {
                    cfg.spec_draft_len =
                        usize::try_from(u64_val(val, "spec_draft_len")?).map_err(bad)?
                }
                "spec_adaptive" => cfg.spec_adaptive = bool_val(val, "spec_adaptive")?,
                "ebm_rerank" => cfg.ebm_rerank = bool_val(val, "ebm_rerank")?,
                "spec_drafter" => {
                    let raw = str_val(val, "spec_drafter")?;
                    cfg.spec_drafter = SpecDrafterChoice::parse(raw).ok_or_else(|| {
                        Error::invalid("spec_drafter must be \"chain\" or \"block\"")
                    })?
                }
                "prefix_cache_tokens" => {
                    cfg.prefix_cache_tokens =
                        usize::try_from(u64_val(val, "prefix_cache_tokens")?).map_err(bad)?
                }
                "max_prompt_tokens" => {
                    cfg.max_prompt_tokens =
                        usize::try_from(u64_val(val, "max_prompt_tokens")?).map_err(bad)?
                }
                "pd_role" => cfg.pd_role = str_val(val, "pd_role")?.to_string(),
                "pd_listen" => cfg.pd_listen = Some(str_val(val, "pd_listen")?.to_string()),
                "pd_peer" => cfg.pd_peer = Some(str_val(val, "pd_peer")?.to_string()),
                "pd_peers" => cfg.pd_peers = Some(str_val(val, "pd_peers")?.to_string()),
                "pd_max_inflight" => {
                    cfg.pd_max_inflight =
                        usize::try_from(u64_val(val, "pd_max_inflight")?).map_err(bad)?
                }
                "tessera" => cfg.tessera = Some(TesseraConfig::from_json(val)?),
                "ninfer" => cfg.ninfer = Some(NinferConfig::from_json(val)?),
                "compat" => cfg.compat = Some(CompatConfig::from_json(val)?),
                "strata" => cfg.strata = Some(StrataConfig::from_json(val)?),
                "scheduler" => {
                    let Json::Obj(spairs) = val else {
                        return Err(Error::invalid("scheduler must be an object"));
                    };
                    for (sk, sv) in spairs {
                        match sk.as_str() {
                            "max_running_requests" => {
                                cfg.scheduler.max_running_requests =
                                    usize::try_from(u64_val(sv, "scheduler.max_running_requests")?)
                                        .map_err(bad)?
                            }
                            "max_batch_tokens" => {
                                cfg.scheduler.max_batch_tokens =
                                    usize::try_from(u64_val(sv, "scheduler.max_batch_tokens")?)
                                        .map_err(bad)?
                            }
                            "chunked_prefill_size" => {
                                cfg.scheduler.chunked_prefill_size =
                                    usize::try_from(u64_val(sv, "scheduler.chunked_prefill_size")?)
                                        .map_err(bad)?
                            }
                            other => {
                                return Err(Error::invalid(format!(
                                    "unknown scheduler key {other:?}"
                                )))
                            }
                        }
                    }
                }
                other => {
                    return Err(Error::invalid(format!(
                        "unknown server config key {other:?}"
                    )))
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads `path` and parses it ([`ServerConfig::from_json`]).
    ///
    /// # Errors
    /// IO / JSON / validation errors.
    pub fn from_file(path: &std::path::Path) -> Result<ServerConfig> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Io(format!("cannot read {}: {e}", path.display())))?;
        ServerConfig::from_json(&Json::parse(&text)?)
    }

    /// Applies `DEEPINFER_SERVER_*` environment overrides on top of
    /// `self`: `HOST`, `PORT`, `API_KEY`, `MODEL_NAME`, `MAX_TOKENS_CAP`,
    /// `REQUEST_TIMEOUT_SECS`, `MAX_CONNECTIONS`, `MAX_BODY_BYTES`,
    /// `SCHED_MAX_RUNNING_REQUESTS`, `SCHED_MAX_BATCH_TOKENS`,
    /// `SCHED_CHUNKED_PREFILL_SIZE`, `SPEC_DRAFT_LEN` (0 disables
    /// speculative serving).
    pub fn apply_env(mut self) -> ServerConfig {
        let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        if let Some(v) = get("DEEPINFER_SERVER_HOST") {
            self.host = v;
        }
        if let Some(v) = get("DEEPINFER_SERVER_DEVICE_ORDINAL") {
            if let Ok(o) = v.parse::<usize>() {
                self.device_ordinal = Some(o);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_WORLD_SIZE") {
            if let Ok(o) = v.parse::<usize>() {
                self.world_size = Some(o);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_WORLD_RANK") {
            if let Ok(o) = v.parse::<usize>() {
                self.world_rank = Some(o);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                self.port = p;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_API_KEY") {
            self.api_key = Some(v);
        }
        if let Some(v) = get("DEEPINFER_SERVER_MODEL_NAME") {
            self.model_name = v;
        }
        if let Some(v) = get("DEEPINFER_SERVER_MAX_TOKENS_CAP") {
            if let Ok(n) = v.parse::<usize>() {
                self.max_tokens_cap = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_REQUEST_TIMEOUT_SECS") {
            if let Ok(n) = v.parse::<u64>() {
                self.request_timeout_secs = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_MAX_CONNECTIONS") {
            if let Ok(n) = v.parse::<usize>() {
                self.max_connections = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_MAX_BODY_BYTES") {
            if let Ok(n) = v.parse::<usize>() {
                self.max_body_bytes = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SCHED_MAX_RUNNING_REQUESTS") {
            if let Ok(n) = v.parse::<usize>() {
                self.scheduler.max_running_requests = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SCHED_MAX_BATCH_TOKENS") {
            if let Ok(n) = v.parse::<usize>() {
                self.scheduler.max_batch_tokens = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SCHED_CHUNKED_PREFILL_SIZE") {
            if let Ok(n) = v.parse::<usize>() {
                self.scheduler.chunked_prefill_size = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SPEC_DRAFT_LEN") {
            if let Ok(n) = v.parse::<usize>() {
                self.spec_draft_len = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SPEC_ADAPTIVE") {
            if let Some(b) = deepinfer_core::env::parse_bool(&v) {
                self.spec_adaptive = b;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_EBM_RERANK") {
            if let Some(b) = deepinfer_core::env::parse_bool(&v) {
                self.ebm_rerank = b;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_SPEC_DRAFTER") {
            if let Some(d) = SpecDrafterChoice::parse(&v) {
                self.spec_drafter = d;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_PREFIX_CACHE_TOKENS") {
            if let Ok(n) = v.parse::<usize>() {
                self.prefix_cache_tokens = n;
            }
        }
        if let Some(v) = get("DEEPINFER_PD_ROLE") {
            self.pd_role = v;
        }
        if let Some(v) = get("DEEPINFER_PD_LISTEN") {
            self.pd_listen = Some(v);
        }
        if let Some(v) = get("DEEPINFER_PD_PEER") {
            self.pd_peer = Some(v);
        }
        if let Some(v) = get("DEEPINFER_PD_PEERS") {
            self.pd_peers = Some(v);
        }
        if let Some(v) = get("DEEPINFER_PD_MAX_INFLIGHT") {
            if let Ok(n) = v.parse::<usize>() {
                self.pd_max_inflight = n;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_MAX_PROMPT_TOKENS") {
            if let Ok(n) = v.parse::<usize>() {
                self.max_prompt_tokens = n;
            }
        }
        // Tessera sidecar overrides: `TESSERA_MODEL` alone enables
        // the proxy with defaults; the rest refine it.
        if let Some(v) = get("DEEPINFER_SERVER_TESSERA_MODEL") {
            let mut tessera = self.tessera.take().unwrap_or_default();
            tessera.model = v;
            self.tessera = Some(tessera);
        }
        if let Some(v) = get("DEEPINFER_SERVER_TESSERA_BINARY") {
            if let Some(tessera) = self.tessera.as_mut() {
                tessera.binary = v;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_TESSERA_ROUTE_ALL") {
            if let Some(tessera) = self.tessera.as_mut() {
                // Upstream 5537415 strict booleans: `1`/`true` enable,
                // `0`/`false`/empty disable, anything else (the old
                // permissive `yes`) is ignored — the default (off) stays.
                tessera.route_all = deepinfer_core::env::parse_bool(&v).unwrap_or(false);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_TESSERA_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                if let Some(tessera) = self.tessera.as_mut() {
                    tessera.port = Some(p);
                }
            }
        }
        // NInfer sidecar overrides: `NINFER_ARTIFACT` alone enables
        // the route with defaults; the rest refine it.
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_ARTIFACT") {
            let mut ninfer = self.ninfer.take().unwrap_or_default();
            ninfer.artifact = v;
            self.ninfer = Some(ninfer);
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_BINARY") {
            if let Some(ninfer) = self.ninfer.as_mut() {
                ninfer.binary = v;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_MODEL_ID") {
            if let Some(ninfer) = self.ninfer.as_mut() {
                ninfer.model_id = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_SPEC") {
            if let Some(ninfer) = self.ninfer.as_mut() {
                ninfer.spec = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_DRAFT_TOKENS") {
            if let Ok(n) = v.parse::<u32>() {
                if let Some(ninfer) = self.ninfer.as_mut() {
                    ninfer.draft_tokens = Some(n);
                }
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_ROUTE_ALL") {
            if let Some(ninfer) = self.ninfer.as_mut() {
                ninfer.route_all = deepinfer_core::env::parse_bool(&v).unwrap_or(false);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_NINFER_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                if let Some(ninfer) = self.ninfer.as_mut() {
                    ninfer.port = Some(p);
                }
            }
        }
        // Compat attach overrides: `COMPAT_HOST`/`COMPAT_PORT`/
        // `COMPAT_MODEL` enable the route (each one fills its field;
        // validation still requires all three at startup).
        // The Strata sidecar (the managed `strata launch` lane).
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_FAMILY") {
            let mut strata = self.strata.take().unwrap_or_default();
            strata.family = v;
            self.strata = Some(strata);
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_BINARY") {
            if let Some(strata) = self.strata.as_mut() {
                strata.binary = v;
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_MODEL") {
            if let Some(strata) = self.strata.as_mut() {
                strata.model = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_MODEL_PATH") {
            if let Some(strata) = self.strata.as_mut() {
                strata.model_path = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_CONTEXT") {
            if let Some(strata) = self.strata.as_mut() {
                strata.context = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_API_KEY") {
            if let Some(strata) = self.strata.as_mut() {
                strata.api_key = Some(v);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                if let Some(strata) = self.strata.as_mut() {
                    strata.port = Some(p);
                }
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_STRATA_ROUTE_ALL") {
            if let Some(strata) = self.strata.as_mut() {
                strata.route_all = deepinfer_core::env::parse_bool(&v).unwrap_or(false);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_COMPAT_HOST") {
            let mut compat = self.compat.take().unwrap_or_default();
            compat.host = v;
            self.compat = Some(compat);
        }
        if let Some(v) = get("DEEPINFER_SERVER_COMPAT_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                let mut compat = self.compat.take().unwrap_or_default();
                compat.port = p;
                self.compat = Some(compat);
            }
        }
        if let Some(v) = get("DEEPINFER_SERVER_COMPAT_MODEL") {
            let mut compat = self.compat.take().unwrap_or_default();
            compat.model = v;
            self.compat = Some(compat);
        }
        if let Some(v) = get("DEEPINFER_SERVER_COMPAT_ROUTE_ALL") {
            if let Some(compat) = self.compat.as_mut() {
                compat.route_all = deepinfer_core::env::parse_bool(&v).unwrap_or(false);
            }
        }
        self
    }

    /// Validates ranges (startup-time failure, not per-request).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] listing the first violated bound.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.host.is_empty(),
            InvalidArgument,
            "host must not be empty"
        );
        ensure!(
            self.keepalive_idle_secs >= 1,
            InvalidArgument,
            "keepalive_idle_secs must be >= 1"
        );
        ensure!(
            self.write_timeout_secs >= 1,
            InvalidArgument,
            "write_timeout_secs must be >= 1"
        );
        ensure!(
            self.max_connections >= 1,
            InvalidArgument,
            "max_connections must be >= 1"
        );
        ensure!(
            self.max_body_bytes >= 1024,
            InvalidArgument,
            "max_body_bytes must be >= 1024"
        );
        ensure!(
            self.request_timeout_secs >= 1,
            InvalidArgument,
            "request_timeout_secs must be >= 1"
        );
        ensure!(
            self.max_tokens_cap >= 1,
            InvalidArgument,
            "max_tokens_cap must be >= 1"
        );
        ensure!(
            self.max_prompt_tokens >= 1,
            InvalidArgument,
            "max_prompt_tokens must be >= 1"
        );
        ensure!(
            self.prefix_cache_tokens <= 1 << 26,
            InvalidArgument,
            "prefix_cache_tokens must be <= 67108864 (64M tokens)"
        );
        ensure!(
            !self.model_name.is_empty(),
            InvalidArgument,
            "model_name must not be empty"
        );
        self.scheduler.validate()?;
        if let Some(key) = &self.api_key {
            ensure!(
                key.len() >= 8,
                InvalidArgument,
                "api_key must be at least 8 characters"
            );
        }
        if let Some(tessera) = &self.tessera {
            ensure!(
                !tessera.model.is_empty(),
                InvalidArgument,
                "tessera config needs a model"
            );
            ensure!(
                !tessera.binary.is_empty(),
                InvalidArgument,
                "tessera config needs a binary"
            );
            ensure!(
                tessera.ready_timeout_secs >= 1,
                InvalidArgument,
                "tessera.ready_timeout_secs must be >= 1"
            );
        }
        if let Some(strata) = &self.strata {
            strata.validate()?;
        }
        if let Some(ninfer) = &self.ninfer {
            ninfer.validate()?;
        }
        if let Some(compat) = &self.compat {
            compat.validate()?;
        }
        Ok(())
    }

    /// The bind socket address `host:port`.
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

fn str_val<'a>(v: &'a Json, name: &str) -> Result<&'a str> {
    v.as_str()
        .ok_or_else(|| Error::invalid(format!("{name} must be a string")))
}

fn bool_val(v: &Json, name: &str) -> Result<bool> {
    v.as_bool()
        .ok_or_else(|| Error::invalid(format!("{name} must be a boolean")))
}

fn u64_val(v: &Json, name: &str) -> Result<u64> {
    v.as_u64()
        .ok_or_else(|| Error::invalid(format!("{name} must be a non-negative integer")))
}

fn bad(e: std::num::TryFromIntError) -> Error {
    Error::invalid(format!("value out of range: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_validates() {
        ServerConfig::default().validate().unwrap();
    }

    #[test]
    fn json_round_trip_and_unknown_keys() {
        let cfg = ServerConfig::from_json(
            &Json::parse(r#"{"port": 9200, "api_key": "sekret-key", "scheduler": {"max_running_requests": 8}}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.port, 9200);
        assert_eq!(cfg.api_key.as_deref(), Some("sekret-key"));
        assert_eq!(cfg.scheduler.max_running_requests, 8);
        assert!(ServerConfig::from_json(&Json::parse(r#"{"port": "x"}"#).unwrap()).is_err());
        assert!(ServerConfig::from_json(&Json::parse(r#"{"nope": 1}"#).unwrap()).is_err());
        // short api key rejected
        assert!(ServerConfig::from_json(&Json::parse(r#"{"api_key": "abc"}"#).unwrap()).is_err());
    }

    #[test]
    fn bind_addr_formats() {
        let cfg = ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            ..ServerConfig::default()
        };
        assert_eq!(cfg.bind_addr(), "127.0.0.1:8088");
    }
    #[test]
    fn env_topology_and_device_fields_parse() {
        // The multi-GPU plane's config slice: device ordinal + world
        // tags via DEEPINFER_SERVER_* (defaults absent/None).
        let base = ServerConfig::default();
        assert_eq!(base.device_ordinal, None);
        assert_eq!((base.world_size, base.world_rank), (None, None));

        std::env::set_var("DEEPINFER_SERVER_DEVICE_ORDINAL", "3");
        std::env::set_var("DEEPINFER_SERVER_WORLD_SIZE", "8");
        std::env::set_var("DEEPINFER_SERVER_WORLD_RANK", "5");
        let cfg = ServerConfig::default().apply_env();
        assert_eq!(cfg.device_ordinal, Some(3));
        assert_eq!(cfg.world_size, Some(8));
        assert_eq!(cfg.world_rank, Some(5));
        std::env::remove_var("DEEPINFER_SERVER_DEVICE_ORDINAL");
        std::env::remove_var("DEEPINFER_SERVER_WORLD_SIZE");
        std::env::remove_var("DEEPINFER_SERVER_WORLD_RANK");

        // Out-of-range ordinals stay None (parse failures are ignored,
        // like every other env knob here).
        std::env::set_var("DEEPINFER_SERVER_DEVICE_ORDINAL", "notanumber");
        let cfg = ServerConfig::default().apply_env();
        assert_eq!(cfg.device_ordinal, None);
        std::env::remove_var("DEEPINFER_SERVER_DEVICE_ORDINAL");
    }
}
