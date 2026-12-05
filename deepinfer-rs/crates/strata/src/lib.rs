//! Strata interop for DeepInfer-rs: the bridge to the
//! [Strata](https://github.com/Niko1221/Strata) local-model system
//! (v0.2.28, engine 0.1.74 — the C++/CUDA/HIP/SYCL/Metal engine, the
//! `strata` Terminal and the desktop app), so that **whatever model
//! ships on Strata runs on our system too** — identified natively,
//! validated natively, and served behind our OpenAI-compatible API.
//!
//! Four bridges, one per axis of the integration (the full design,
//! contracts and validation matrix: `docs/STRATA.md`):
//!
//! * **The catalog** ([`catalog`]): Strata's model registry — the
//!   GGUF fingerprints, the per-family download sources with their
//!   `released` switches — parsed generically, so a family Strata
//!   adds tomorrow parses without a code change here. The folder
//!   scan mirrors `strata scan`: what a folder holds, what is
//!   missing, whether it can start.
//! * **The artifacts** ([`gguf`], [`artifact`], [`quant`]): the GGUF
//!   v3 container (header, metadata KV, tensor directory, split
//!   shards) and the `.strata` v1.x container (header frame, section
//!   table, expert directory, GGUF_RAW expert bodies), with every
//!   quant format the engine defines — the ggml classics, the
//!   K-quants, IQ4_NL/IQ4_XS, NVFP4/MXFP4, the PrismML ternary
//!   Q1_0/Q2_0, and Strata's own S_K / SF4 / MX8 codecs — each with
//!   exact block math and reference dequantizers ported from the
//!   engine's scalar reference (`engine/src/quant/dequant.cpp`,
//!   `sk_codecs.cpp`).
//! * **The model families** ([`gguf::ModelFamily`]): the
//!   `general.architecture` strings Strata's reader guards on
//!   (`qwen4exp`, `qwen35moe`, `hy_v4_flash`, `inkling2*`,
//!   `bailing_moe_v3*`), with the same recognises-but-does-not-run
//!   refusal the engine gives a family its build does not carry.
//! * **The serving lane** ([`sidecar`]): a managed `strata launch`
//!   sidecar — plan-first (`--plan --output json`), spawn
//!   (`--family <f> --model <m> --yes --no-tui --port <p>`),
//!   health-wait, status and stop — speaking the OpenAI shapes on
//!   the port Strata's server owns, proxied under our API by the
//!   server's generic relay (the same lane as tessera / NInfer /
//!   OpenAI-compat attach: `docs/ENGINES-2026.md`).
//!
//! Validation: every wire contract this crate implements (the
//! launch/plan/status/scan JSON shapes, the fingerprint schema, the
//! container layouts, the codec block sizes) was read out of the
//! real v0.2.28 tree (shallow clone, Dec 5 2026) and is pinned by
//! tests against fixtures extracted from it. The crate is
//! zero-dependency by project rule (`deepinfer-core` only); nothing
//! here links, embeds or vendor-copies Strata — the bridges are
//! documented contracts, exercised against a mock `strata` CLI that
//! honors them (`src/bin/mock-strata-launch.rs`).
//!
//! Follow-up lanes (documented in `docs/STRATA.md`): the IQ1/IQ2/IQ3
//! dequantizers (block math shipped, value decode not yet), the
//! zstd-compressed `.strata` manifest (Section 0 — a pure-Rust zstd
//! decoder is its own project), and native execution of the
//! `qwen4exp` graph on our runtime (the tensor directory and the
//! codec layer this crate ships are the prerequisite).

pub mod artifact;
pub mod catalog;
pub mod gguf;
pub mod quant;
pub mod sidecar;
