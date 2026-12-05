//! Engine routing: given a model spec and the host (or fleet peer)
//! hardware, decide which engine serves it — our native cudarc path
//! or a tessera backend — and with which tessera run target.
//!
//! The routing matrix (the policy `route` implements):
//!
//! | Model spec | Hardware | Route |
//! |---|---|---|
//! | native (DeepSeek-lineage) | NVIDIA | [`Route::Native`] — the FlashMLA/tcgen05 kernel path |
//! | native | AMD GPU | [`Route::Tessera`] with [`Backend::Rocm`] |
//! | native | Apple Metal | [`Route::Tessera`] with [`Backend::Metal`] |
//! | native | CPU | [`Route::Tessera`] with [`Backend::Host`] |
//! | native | NVIDIA + non-NVIDIA P/D peer | [`Route::HybridPd`]: prefill native, decode on the peer's tessera backend |
//! | any `hf:` / `tessera:` recipe | any | [`Route::Tessera`] with the recipe, on the best backend |
//! | `ninfer:<artifact>` | any | [`Route::Ninfer`] — the managed NInfer sidecar (hardware-independent) |
//! | `strata:<family>[:<model>]` | any | [`Route::Strata`] — the managed `strata launch` sidecar (hardware-independent; see `deepinfer-strata`) |
//! | `openai:<host>:<port>/<model>` | any | [`Route::OpenAiCompat`] — attach a running engine (hardware-independent) |
//!
//! Native routing keeps every feature our engine owns (DSA selection,
//! DSpark speculation and rollback, EPLB, P/D on the CUDA path, paged
//! prefix caching, structured output); tessera routing trades those for
//! model and hardware breadth — the whole point of the bridge.
//!
//! The builtin recipe catalog mirrors the `tessera` embedded catalog
//! (`frontend/recipe/catalog.json`, `version` field aside) so model
//! aliases resolve without network access; the live catalog at
//! `https://tessera.kindlingai.dev/catalog.json` stays the source of
//! truth on the tessera side.

use deepinfer_core::{ensure, Error, Result};
use std::path::PathBuf;

/// A tessera run target (the backends `tessera-run`/`tessera-run-device`
/// execute plans on).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// NVIDIA GPUs (their CUDA rule crates).
    Cuda,
    /// AMD GPUs (their ROCm rule crates).
    Rocm,
    /// Apple GPUs (their Metal rule crates).
    Metal,
    /// The host CPU (their CPU kernels and JIT).
    Host,
}

impl Backend {
    /// The spelling used in config JSON and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Rocm => "rocm",
            Backend::Metal => "metal",
            Backend::Host => "host",
        }
    }
}

/// Host hardware the router knows about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hardware {
    /// An NVIDIA GPU (our native path's only target).
    NvidiaGpu,
    /// An AMD GPU (ROCm).
    AmdGpu,
    /// An Apple GPU (Metal).
    AppleMetal,
    /// CPU only.
    Cpu,
}

impl Hardware {
    /// The tessera backend this hardware routes to.
    pub fn backend(self) -> Backend {
        match self {
            Hardware::NvidiaGpu => Backend::Cuda,
            Hardware::AmdGpu => Backend::Rocm,
            Hardware::AppleMetal => Backend::Metal,
            Hardware::Cpu => Backend::Host,
        }
    }
}

/// Best-effort host hardware detection. Order matters: a PCI vendor
/// match wins (NVIDIA `0x10de`, AMD `0x1002`), then an Apple target
/// defaults to Metal, everything else is CPU. Detection is advisory —
/// the explicit configuration always overrides it, and the function
/// never fails (an unreadable `/sys` degrades to [`Hardware::Cpu`]).
pub fn detect_host() -> Hardware {
    if let Ok(dir) = std::fs::read_dir("/sys/bus/pci/devices") {
        let mut vendors = Vec::new();
        for entry in dir.flatten() {
            if let Ok(vendor) = std::fs::read_to_string(entry.path().join("vendor")) {
                vendors.push(vendor.trim().to_lowercase());
            }
        }
        if vendors.iter().any(|v| v.ends_with("10de")) {
            return Hardware::NvidiaGpu;
        }
        if vendors.iter().any(|v| v.ends_with("1002")) {
            return Hardware::AmdGpu;
        }
    }
    if cfg!(target_vendor = "apple") {
        return Hardware::AppleMetal;
    }
    Hardware::Cpu
}

/// Which model to serve, by spec string.
///
/// Spellings: `native` (or any of its aliases — see [`ModelSpec`]'s
/// `as_str`), `hf:<owner>/<name>` (a Hugging Face checkpoint through
/// the tessera recipe loader), `tessera:<recipe>` (a tessera catalog
/// recipe id), a bare path to a local checkpoint directory,
/// `ninfer:<artifact>` (an NInfer v3 `.ninfer` artifact served by the
/// managed sidecar — see [`crate::ninfer`]), or
/// `openai:<host>:<port>/<model>` (an already-running
/// OpenAI-compatible engine attached by address — vLLM, SGLang,
/// llama.cpp, ollama, a remote tessera-serve).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    /// Our DeepSeek-lineage model on the native path.
    Native,
    /// A Hugging Face checkpoint (`hf:Qwen/Qwen3-0.6B`).
    Hf {
        /// Repo owner.
        owner: String,
        /// Repo name.
        name: String,
    },
    /// A tessera catalog recipe (`tessera:qwen3-0.6b`).
    Tessera {
        /// Recipe id (a catalog family or one of its aliases).
        recipe: String,
    },
    /// A local checkpoint directory path.
    Local {
        /// The directory.
        path: PathBuf,
    },
    /// An NInfer v3 `.ninfer` artifact, served by the managed
    /// `ninfer-serve` sidecar (see [`crate::ninfer`]).
    Ninfer {
        /// The artifact path (or name under NInfer's model dir).
        artifact: String,
    },
    /// A Strata family, served by the managed `strata launch`
    /// sidecar (`strata:<family>` or `strata:<family>:<model>`; see
    /// `deepinfer-strata` — any family the installed Terminal
    /// knows).
    Strata {
        /// The family selector.
        family: String,
        /// The model / pack selector (when the spec carried one).
        model: Option<String>,
    },
    /// An already-running OpenAI-compatible engine, attached by
    /// address (see [`crate::ninfer::OpenAiCompat`]).
    OpenAiCompat {
        /// Endpoint host.
        host: String,
        /// Endpoint port.
        port: u16,
        /// The model the endpoint serves (the routing key).
        model: String,
    },
}

impl ModelSpec {
    /// Parses a spec string.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on empty input or a bare `hf:`/
    /// `tessera:` prefix without a value.
    pub fn parse(text: &str) -> Result<ModelSpec> {
        let text = text.trim();
        ensure!(!text.is_empty(), InvalidArgument, "model spec: empty");
        if let Some(rest) = text.strip_prefix("hf:") {
            let (owner, name) = rest.split_once('/').ok_or_else(|| {
                Error::invalid(format!("model spec {text:?}: hf: wants owner/name"))
            })?;
            ensure!(
                !owner.is_empty() && !name.is_empty(),
                InvalidArgument,
                "model spec {text:?}: empty owner or name"
            );
            return Ok(ModelSpec::Hf {
                owner: owner.to_string(),
                name: name.to_string(),
            });
        }
        if let Some(rest) = text.strip_prefix("tessera:") {
            ensure!(
                !rest.is_empty(),
                InvalidArgument,
                "model spec {text:?}: tessera: wants a recipe id"
            );
            return Ok(ModelSpec::Tessera {
                recipe: rest.to_string(),
            });
        }
        if let Some(rest) = text.strip_prefix("ninfer:") {
            ensure!(
                !rest.is_empty(),
                InvalidArgument,
                "model spec {text:?}: ninfer: wants an artifact path"
            );
            return Ok(ModelSpec::Ninfer {
                artifact: rest.to_string(),
            });
        }
        if let Some(rest) = text.strip_prefix("strata:") {
            let (family, model) = match rest.split_once(':') {
                Some((family, model)) => (family.to_string(), Some(model.to_string())),
                None => (rest.to_string(), None),
            };
            ensure!(
                !family.is_empty(),
                InvalidArgument,
                "model spec {text:?}: strata: wants a family"
            );
            return Ok(ModelSpec::Strata { family, model });
        }
        if let Some(rest) = text.strip_prefix("openai:") {
            let (endpoint, model) = rest.rsplit_once('/').ok_or_else(|| {
                Error::invalid(format!(
                    "model spec {text:?}: openai: wants host:port/model"
                ))
            })?;
            ensure!(
                !model.is_empty(),
                InvalidArgument,
                "model spec {text:?}: openai: wants host:port/model"
            );
            let (host, port) = crate::ninfer::OpenAiCompat::parse_host_port(endpoint)?;
            return Ok(ModelSpec::OpenAiCompat {
                host,
                port,
                model: model.to_string(),
            });
        }
        // A bare `.ninfer` artifact path is an NInfer spec too (the
        // suffix is NInfer's own artifact format).
        if text.ends_with(".ninfer") {
            return Ok(ModelSpec::Ninfer {
                artifact: text.to_string(),
            });
        }
        if text == "native" || text == "deepseek-v4.1-flash" || text == "deepinfer" {
            return Ok(ModelSpec::Native);
        }
        Ok(ModelSpec::Local {
            path: PathBuf::from(text),
        })
    }

    /// The canonical spec string (round trips through
    /// [`ModelSpec::parse`]).
    pub fn as_string(&self) -> String {
        match self {
            ModelSpec::Native => "native".to_string(),
            ModelSpec::Hf { owner, name } => format!("hf:{owner}/{name}"),
            ModelSpec::Tessera { recipe } => format!("tessera:{recipe}"),
            ModelSpec::Local { path } => path.display().to_string(),
            ModelSpec::Ninfer { artifact } => format!("ninfer:{artifact}"),
            ModelSpec::Strata { family, model } => match model {
                Some(model) => format!("strata:{family}:{model}"),
                None => format!("strata:{family}"),
            },
            ModelSpec::OpenAiCompat { host, port, model } => {
                format!("openai:{host}:{port}/{model}")
            }
        }
    }

    /// Whether the spec resolves to our native model family.
    pub fn is_native(&self) -> bool {
        matches!(self, ModelSpec::Native)
    }
}

/// One recipe family in the builtin catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeFamily {
    /// The family id (also its first alias).
    pub family: &'static str,
    /// Aliases that resolve to the family (spellings users type).
    pub aliases: &'static [&'static str],
}

/// The builtin tessera recipe catalog, mirroring the embedded
/// `frontend/recipe/catalog.json` families (the live catalog at
/// `https://tessera.kindlingai.dev/catalog.json` is the upstream source
/// of truth; this mirror keeps alias resolution offline and gets
/// refreshed with the tessera checkout it shipped with).
pub const BUILTIN_FAMILIES: &[RecipeFamily] = &[
    RecipeFamily {
        family: "embeddinggemma-2",
        aliases: &[
            "embeddinggemma",
            "embedding gemma",
            "google/embeddinggemma-2",
        ],
    },
    RecipeFamily {
        family: "flux2-klein",
        aliases: &[
            "flux",
            "flux2",
            "flux 2",
            "flux klein",
            "flux2 klein",
            "black-forest-labs/FLUX.2-klein-4B",
        ],
    },
    RecipeFamily {
        family: "gemma-4-e4b",
        aliases: &[
            "gemma",
            "gemma 4",
            "gemma 4 e4b",
            "gemma4",
            "google/gemma-4-E4B-it",
        ],
    },
    RecipeFamily {
        family: "qwen3-0.6b",
        aliases: &["qwen3 0.6b", "qwen 0.6b", "qwen3 small", "Qwen/Qwen3-0.6B"],
    },
    RecipeFamily {
        family: "qwen3.8-27b",
        aliases: &[
            "qwen3.8",
            "qwen 3.8",
            "qwen3.8 27b",
            "qwen 27b",
            "qwen 27b model",
            "Qwen/Qwen3.8-27B",
        ],
    },
];

/// Resolves a recipe spelling (family id or alias, case-sensitive) to
/// its family id in the builtin catalog.
pub fn resolve_recipe(text: &str) -> Option<&'static str> {
    let text = text.trim();
    BUILTIN_FAMILIES
        .iter()
        .find(|f| f.family == text || f.aliases.contains(&text))
        .map(|f| f.family)
}

/// Which engine serves a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    /// Our cudarc path: the native model, full feature set.
    Native,
    /// A tessera backend serves the model (recipe or bridged native
    /// checkpoint).
    Tessera {
        /// The tessera run target.
        backend: Backend,
        /// The model as the sidecar takes it (recipe id, `hf:` spec
        /// or path).
        model: String,
    },
    /// The managed NInfer sidecar serves the artifact
    /// (hardware-independent — NInfer is a pinned consumer-GPU
    /// engine; see [`crate::ninfer`]).
    Ninfer {
        /// The v3 `.ninfer` artifact path.
        artifact: String,
    },
    /// The managed `strata launch` sidecar serves the family
    /// (hardware-independent — it is the Terminal that picks the
    /// engine and the memory plan; see `deepinfer-strata`).
    Strata {
        /// The family selector.
        family: String,
        /// The model / pack selector.
        model: Option<String>,
    },
    /// An already-running OpenAI-compatible engine serves the model
    /// (hardware-independent attach; see
    /// [`crate::ninfer::OpenAiCompat`]).
    OpenAiCompat {
        /// Endpoint host.
        host: String,
        /// Endpoint port.
        port: u16,
        /// The model the endpoint serves.
        model: String,
    },
    /// Heterogeneous prefill/decode: prefill on one engine, decode on
    /// another, with the portable KV hand-off
    /// ([`crate::kvhandoff`]) moving the cache between them.
    HybridPd {
        /// The prefill engine.
        prefill: Box<Route>,
        /// The decode engine.
        decode: Box<Route>,
    },
}

/// Router knobs beyond spec and hardware.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteOptions {
    /// Force the tessera route even on NVIDIA hardware (benchmarks,
    /// parity diffs).
    pub force_tessera: bool,
    /// The hardware of a configured P/D peer (the decode side of a
    /// disaggregated pair); `None` keeps serving monolithic.
    pub pd_peer_hardware: Option<Hardware>,
}

/// Routes `spec` on `hardware` (see the module matrix).
///
/// # Errors
/// [`Error::InvalidArgument`] when a `tessera:` recipe does not resolve
/// in the builtin catalog (the sidecar refuses unknown recipes before
/// spawning, so the error surfaces at configuration time).
pub fn route(spec: &ModelSpec, hardware: Hardware, opts: &RouteOptions) -> Result<Route> {
    let backend = hardware.backend();
    let tessera_model = match spec {
        ModelSpec::Native => "native".to_string(),
        ModelSpec::Hf { owner, name } => format!("hf:{owner}/{name}"),
        ModelSpec::Tessera { recipe } => {
            let family = resolve_recipe(recipe).ok_or_else(|| {
                Error::invalid(format!(
                    "route: unknown tessera recipe {recipe:?} (builtin: {})",
                    BUILTIN_FAMILIES
                        .iter()
                        .map(|f| f.family)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
            family.to_string()
        }
        ModelSpec::Local { path } => path.display().to_string(),
        // Hardware-independent sidecar routes: these never ride a
        // tessera backend.
        ModelSpec::Ninfer { artifact } => {
            return Ok(Route::Ninfer {
                artifact: artifact.clone(),
            })
        }
        ModelSpec::OpenAiCompat { host, port, model } => {
            return Ok(Route::OpenAiCompat {
                host: host.clone(),
                port: *port,
                model: model.clone(),
            })
        }
        ModelSpec::Strata { family, model } => {
            return Ok(Route::Strata {
                family: family.clone(),
                model: model.clone(),
            })
        }
    };
    // Foreign models always go to tessera, on whatever the host has.
    if !spec.is_native() {
        return Ok(Route::Tessera {
            backend,
            model: tessera_model,
        });
    }
    // Heterogeneous P/D: prefill stays on the NVIDIA side, decode
    // rides the peer's tessera backend.
    if let Some(peer) = opts.pd_peer_hardware {
        if peer != Hardware::NvidiaGpu {
            return Ok(Route::HybridPd {
                prefill: Box::new(Route::Native),
                decode: Box::new(Route::Tessera {
                    backend: peer.backend(),
                    model: tessera_model,
                }),
            });
        }
    }
    if hardware == Hardware::NvidiaGpu && !opts.force_tessera {
        return Ok(Route::Native);
    }
    Ok(Route::Tessera {
        backend,
        model: tessera_model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_round_trip() {
        for text in [
            "native",
            "deepseek-v4.1-flash",
            "hf:Qwen/Qwen3-0.6B",
            "tessera:qwen 0.6b",
            "/checkpoints/local-model",
            "ninfer:models/qwen3_8_27b.ninfer",
            "openai:127.0.0.1:8000/qwen3_8_27b",
        ] {
            let spec = ModelSpec::parse(text).unwrap();
            let back = ModelSpec::parse(&spec.as_string()).unwrap();
            assert_eq!(back, spec, "{text}");
        }
    }

    #[test]
    fn spec_errors() {
        assert!(ModelSpec::parse("").is_err());
        assert!(ModelSpec::parse("hf:Qwen").is_err());
        assert!(ModelSpec::parse("hf:/x").is_err());
        assert!(ModelSpec::parse("tessera:").is_err());
        assert!(ModelSpec::parse("ninfer:").is_err());
        assert!(ModelSpec::parse("strata:").is_err());
        assert!(ModelSpec::parse("openai:127.0.0.1:8000").is_err());
        assert!(ModelSpec::parse("openai:127.0.0.1:8000/").is_err());
        assert!(ModelSpec::parse("openai:127.0.0.1:abc/m").is_err());
        assert!(ModelSpec::parse("openai::8000/m").is_err());
    }

    #[test]
    fn strata_specs_roundtrip_and_route() {
        for (spec, want_model) in [
            ("strata:qwen", None),
            ("strata:hy4-flash:sq-96", Some("sq-96")),
        ] {
            let parsed = ModelSpec::parse(spec).unwrap();
            assert_eq!(parsed.as_string(), spec);
            let ModelSpec::Strata { family, model } = &parsed else {
                panic!("expected a Strata spec for {spec:?}");
            };
            assert!(!family.is_empty());
            assert_eq!(model.as_deref(), want_model);
            for hw in [
                Hardware::NvidiaGpu,
                Hardware::AmdGpu,
                Hardware::AppleMetal,
                Hardware::Cpu,
            ] {
                let Route::Strata { family, model } =
                    route(&parsed, hw, &RouteOptions::default()).expect("routes")
                else {
                    panic!("expected a Strata route for {spec:?}");
                };
                assert!(!family.is_empty());
                assert_eq!(model.as_deref(), want_model);
            }
        }
        // A bare strata: family with a model: family only.
        let ModelSpec::Strata { family, model } =
            ModelSpec::parse("strata:qwen36:ud-q4_k_xl").unwrap()
        else {
            panic!("expected a Strata spec");
        };
        assert_eq!(
            (family.as_str(), model.as_deref()),
            ("qwen36", Some("ud-q4_k_xl"))
        );
    }

    #[test]
    fn sidecar_specs_route_hardware_independently() {
        for hw in [
            Hardware::NvidiaGpu,
            Hardware::AmdGpu,
            Hardware::AppleMetal,
            Hardware::Cpu,
        ] {
            let r = route(
                &ModelSpec::parse("ninfer:models/qwen3_8_27b.ninfer").unwrap(),
                hw,
                &RouteOptions::default(),
            )
            .unwrap();
            assert_eq!(
                r,
                Route::Ninfer {
                    artifact: "models/qwen3_8_27b.ninfer".to_string(),
                },
                "{hw:?}"
            );
            let r = route(
                &ModelSpec::parse("openai:127.0.0.1:8000/qwen3_8_27b").unwrap(),
                hw,
                &RouteOptions::default(),
            )
            .unwrap();
            assert_eq!(
                r,
                Route::OpenAiCompat {
                    host: "127.0.0.1".to_string(),
                    port: 8000,
                    model: "qwen3_8_27b".to_string(),
                },
                "{hw:?}"
            );
        }
    }

    #[test]
    fn native_stays_native_on_nvidia() {
        let r = route(
            &ModelSpec::parse("native").unwrap(),
            Hardware::NvidiaGpu,
            &RouteOptions::default(),
        )
        .unwrap();
        assert_eq!(r, Route::Native);
    }

    #[test]
    fn native_maps_onto_tessera_elsewhere() {
        for (hw, backend) in [
            (Hardware::AmdGpu, Backend::Rocm),
            (Hardware::AppleMetal, Backend::Metal),
            (Hardware::Cpu, Backend::Host),
        ] {
            let r = route(&ModelSpec::Native, hw, &RouteOptions::default()).unwrap();
            assert_eq!(
                r,
                Route::Tessera {
                    backend,
                    model: "native".to_string(),
                },
                "{hw:?}"
            );
        }
    }

    #[test]
    fn forced_tessera_beats_native() {
        let r = route(
            &ModelSpec::Native,
            Hardware::NvidiaGpu,
            &RouteOptions {
                force_tessera: true,
                ..RouteOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            r,
            Route::Tessera {
                backend: Backend::Cuda,
                model: "native".to_string(),
            }
        );
    }

    #[test]
    fn heterogeneous_pd_splits_engines() {
        let r = route(
            &ModelSpec::Native,
            Hardware::NvidiaGpu,
            &RouteOptions {
                pd_peer_hardware: Some(Hardware::AppleMetal),
                ..RouteOptions::default()
            },
        )
        .unwrap();
        match r {
            Route::HybridPd { prefill, decode } => {
                assert_eq!(*prefill, Route::Native);
                assert_eq!(
                    *decode,
                    Route::Tessera {
                        backend: Backend::Metal,
                        model: "native".to_string(),
                    }
                );
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn foreign_models_route_to_tessera_everywhere() {
        for hw in [
            Hardware::NvidiaGpu,
            Hardware::AmdGpu,
            Hardware::AppleMetal,
            Hardware::Cpu,
        ] {
            let r = route(
                &ModelSpec::parse("hf:Qwen/Qwen3-0.6B").unwrap(),
                hw,
                &RouteOptions::default(),
            )
            .unwrap();
            assert_eq!(
                r,
                Route::Tessera {
                    backend: hw.backend(),
                    model: "hf:Qwen/Qwen3-0.6B".to_string(),
                },
                "{hw:?}"
            );
        }
    }

    #[test]
    fn recipes_resolve_through_aliases() {
        assert_eq!(resolve_recipe("qwen3-0.6b"), Some("qwen3-0.6b"));
        assert_eq!(resolve_recipe("qwen 0.6b"), Some("qwen3-0.6b"));
        assert_eq!(resolve_recipe("Qwen/Qwen3-0.6B"), Some("qwen3-0.6b"));
        assert_eq!(resolve_recipe("flux klein"), Some("flux2-klein"));
        assert_eq!(resolve_recipe("gemma 4"), Some("gemma-4-e4b"));
        assert_eq!(resolve_recipe("no such model"), None);
        // Routing normalizes aliases to family ids.
        let r = route(
            &ModelSpec::parse("tessera:qwen 27b").unwrap(),
            Hardware::Cpu,
            &RouteOptions::default(),
        )
        .unwrap();
        assert_eq!(
            r,
            Route::Tessera {
                backend: Backend::Host,
                model: "qwen3.8-27b".to_string(),
            }
        );
    }

    #[test]
    fn unknown_recipe_is_a_config_time_error() {
        let err = route(
            &ModelSpec::parse("tessera:not-a-recipe").unwrap(),
            Hardware::Cpu,
            &RouteOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("not-a-recipe"), "{err}");
        assert!(err.to_string().contains("qwen3-0.6b"), "{err}");
    }

    #[test]
    fn detection_never_fails() {
        // Detection is advisory: whatever this host is, it must return
        // a concrete answer without panicking (the explicit
        // configuration overrides it anyway).
        let _hw = detect_host();
    }

    #[test]
    fn builtin_families_are_unique() {
        let mut seen = std::collections::BTreeSet::new();
        for f in BUILTIN_FAMILIES {
            assert!(seen.insert(f.family), "duplicate family {}", f.family);
            for a in f.aliases {
                assert!(
                    resolve_recipe(a) == Some(f.family),
                    "alias {a} resolves wrong"
                );
            }
        }
    }
}
