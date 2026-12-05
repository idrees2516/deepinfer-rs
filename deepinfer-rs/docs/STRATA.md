# The Strata lane — whatever ships on Strata runs on our system

> The deep integration of [Strata](https://github.com/Niko1221/Strata)
> (v0.2.28, engine 0.1.74 — the C++/CUDA/HIP/SYCL/Metal inference
> engine, the `strata` Terminal and the desktop app that run big
> models on consumer hardware): the model catalog, the artifact
> formats, the quant codecs and the serving launcher, all read out
> of the real v0.2.28 tree and pinned by tests against fixtures
> extracted from it. Companion docs: `ENGINES-2026.md` (the engine
> landscape), `TESSERA.md` (the first foreign-engine bridge),
> `XPOOL.md` (the KV-pool paper mapping onto MFlashKV).

The goal, from the integration brief: *"whatever model comes on that
system should be runnable on our system."* Strata is a **catalog,
not a single model** — it ships families as varied as
Qwen3.8-Flash-Next (a sparse-attention MoE with a PrismML ternary
2-bit encoding), Tencent Hy4-Flash (220B-A12B, LatentMoE over
`.strata` artifact shards, SSD-tiered), Thinking Machines Inkling 2
Mini (a 24→48 **looped** MoE with the DFlash2 drafter — see
`RESEARCH-LOOPED-EBM.md`), inclusionAI Ling-3.2-Air (KDA + ALF-LB MoE
with FWHT-128 slabs) and Qwen4-35B-A3B (the MSA2-family cousin of
our `m4` crate's target) — and it adds more every release. The lane
this crate ships is built so those additions need **no code change
here**: the catalog is data on their side and is parsed as data on
ours; the launcher is driven by plan-first CLI contracts; the
containers are read from their own layouts.

## What Strata is (the v0.2.28 facts, sources named)

* **Three parts** (`AGENTS.md` of the tree): the **engine**
  (`engine/src` + `engine/metal`, `engine/sycl` — C++/CUDA/HIP/SYCL/
  Metal, a ggml-lineage engine with Strata's own quant codecs), the
  **Terminal** (`strata.py`, `strata_cli`, `strata_control` — the
  `strata` command agents use: `strata launch`, `strata scan`,
  `strata connect`), and the **app** (a Tauri shell). The server
  itself (`terminal/serve/server.py`) speaks OpenAI Chat
  Completions + Responses, Anthropic Messages, and a web page, at
  `http://127.0.0.1:<port>` with `GET /health`.
* **The families** (`engine/include/strata/artifact/
  model_family.hpp`): `qwen4exp` (Qwen3.8-Flash-Next and its
  fine-tunes — the one family the default build runs),
  `qwen35moe`, `hy_v4_flash`, `inkling2*`, `bailing_moe_v3*` /
  `ling_3_2_air`. A family the reader recognises but the engine
  does not run is **refused with its own error message**, never
  mis-run — our `ModelFamily` ports that contract verbatim.
* **The formats**: GGUF v3 for the Qwen-lineage packs (with
  Strata's own tensor types 39–42: MXFP4, NVFP4, the PrismML
  ternary Q1_0/Q2_0 — `gguf-py` cannot even represent the last),
  `.strata` v1.x artifacts for the native families (Hy4, Inkling,
  Ling, the Qwen4 tiers: a sectioned container with a zstd manifest
  and an expert directory), MTP draft layers, Vision shards and
  `Loop.safetensors` (their own looped-adapter extras).
* **The catalog** (`terminal/data/`): `gguf_fingerprints.json` (the
  24-entry `family/model` fingerprint table `strata scan`
  identifies folders by), the per-family `*-sources.json` download
  manifests with their **`released` release switches**, and
  `settings-register.json` (the engine's env-var registry).

## The four bridges (`crates/strata`, `deepinfer-strata`)

Zero-dependency by project rule (`deepinfer-core` only); nothing
links, embeds or vendor-copies Strata — every bridge is a documented
contract, exercised against a mock `strata` CLI
(`src/bin/mock-strata-launch.rs`) that honors them, with the real
v0.2.28 data files as test fixtures.

| Bridge | Module | The contract (read out of the v0.2.28 tree) |
|---|---|---|
| **The catalog** | `catalog` | `gguf_fingerprints.json` (`family/model` → arch, tensors, bytes, per-quant `expert_bytes`, files, repo) and the `<family>-sources.json` schema (`note`, `released`, `sources: [{kind, base}]`), parsed **generically** — a family Strata adds tomorrow parses unchanged. `scan_folder` mirrors the core of `strata scan`: found files, missing files named, `can_start`, an own build is `custom` (never a failure). |
| **The artifacts** | `gguf`, `artifact` | The GGUF v3 container: magic/version (`v3` only), **tensor count before metadata count** in the header, every metadata value type (arrays included), the tensor directory (duplicate names refused), `general.alignment`, data-section spans via the quant registry, the split-shard grammar (`<name>-NNNNN-of-MMMMM.gguf`, **a missing shard is an error that names it**) and the `split.*` keys of later shards. The `.strata` v1.x container: the 4 KiB header frame (`STRATA\0\x01`, flags→minor version, profile, 6-section table, engram sha), the **evidence-based 4 KiB / 16 KiB layout probe** (both tables checked against what a real table must satisfy; ambiguous refused, torn old files still open and fail later where they are short), the expert directory (32 B rows + the v1.1 vram order table), and the GGUF_RAW expert-body header. |
| **The codecs** | `quant` | Every `enum ggml_type` id Strata defines (0–42, the 34 live ones), every block layout `static_assert`-ed in `strata-quant-common.h` (elements/bytes per block, bpw), and the **reference dequantizers ported from the engine's scalar reference** (`dequant.cpp`, `sk_codecs.cpp` — same float operations): the classics, the K-quants, IQ4_NL/IQ4_XS, MXFP4/NVFP4 (the halved E8M0/UE4M3 scale decoders), the PrismML ternary Q2_0, and Strata's own S_K super-block codecs (S1_25's 4D-lattice codebook, S1_5's base-3 trits, S2_K…S8_K) plus SF4 (lossless NVFP4) and MX8 (lossless MXFP8). |
| **The families** | `gguf::ModelFamily` | The `general.architecture` → family mapping, alias for alias, with the engine's titles and its recognises-but-does-not-run refusal texts. |
| **The serving lane** | `sidecar` | A managed `strata launch`: **plan-first** (`--plan --output json` — the plan kept as raw JSON with typed accessors for the stable fields, so new plan fields parse), **spawn** (`--family <f> --model <m> --yes --no-tui --port <p> --output json` — the reply line read off the child's piped stdout because **the launcher returns and leaves the server running**), health-wait (`GET /health` → `{"loaded": bool}`), `chat` / `chat_stream` against `/v1/chat/completions` (verbatim OpenAI-shaped bodies, SSE relayed event by event), `status` / `stop`, and the `--api-key-env` key-passing contract (the launch reply deliberately reports only `"set"`, never the key). |

The launch/plan/status JSON shapes this lane implements (all pinned
by tests against the mock):

```json
{"schema_version":1,"ok":true,"plan":{"model":{"title":…,"model_gb":…},"download":{"text":…},"drafting":…},"warnings":[…]}
{"schema_version":1,"ok":true,"name":…,"profile":…,"urls":["http://127.0.0.1:8080"],"reused":…,"api_key":"set"|null,"tuned":…}
{"schema_version":1,"ok":false,"error":{"code":2,"message":…}}
{"schema_version":1,"ok":true,"serving":false,"engine_problem":…,"message":…}
{"schema_version":1,"ok":true,"running":[…the launch rows…]}
```

## The server lane (how a Strata model serves behind our API)

`deepinfer-server` gains a `strata` config section (env overrides
`DEEPINFER_SERVER_STRATA_*`; `route_all` or model-matched routing,
verbatim passthrough, incremental SSE relay, `502` failures — the
same generic relay as the tessera / NInfer / compat lanes, tried
first because it is the any-family lane):

```json
{
  "strata": {
    "binary": "strata",
    "family": "qwen",
    "model": "iq2_xs",
    "context": "128k",
    "route_all": false,
    "ready_timeout_secs": 900
  }
}
```

The routing spec `strata:<family>[:<model>]` (e.g. `strata:qwen`,
`strata:hy4-flash:sq-96`) joins the engine specs of
`crates/tessera/src/route.rs`; it is hardware-independent — it is
the Terminal that picks the engine, the memory plan and the tuning.

## Validation matrix

Everything below was read out of the shallow clone of the v0.2.28
tree (Dec 5 2026) and is pinned by the crate's 32 tests:

* **Block math**: every `static_assert` of `strata-quant-common.h`
  (`block_math_matches_the_engine_static_asserts`), including the
  fingerprints' own figures (Q2_0 = 2.25 bpw exactly).
* **Dequant goldens**: hand-computed vectors for the classics,
  MXFP4/NVFP4, the K-quants (the ggml aux-scale shuffle of Q3_K
  included), IQ4_NL/IQ4_XS, the PrismML ternary, every S_K codec
  (the S1_25 lattice codebook and S1_5 trit order included), SF4
  and MX8, and the float8 scale decoders (the halved UE4M3/E8M0).
  The IQ1/IQ2/IQ3 value decoders (the lattice grids of ggml-common
  part 2) are the documented follow-up — their block math ships,
  `dequant_row` returns a structured error naming the type.
* **Containers**: GGUF roundtrips against a writer built in the
  tests (every metadata type, tensor spans, the Q2_0 tensor
  dequantized through the same reader), every error shape (bad
  magic, wrong version, absurd counts, unknown type ids, tensors
  past EOF, duplicate names), the shard grammar and its
  missing-shard error, and `.strata` containers in both layouts
  (roundtrip, vram order, the ambiguity/neither/overlap evidence
  rules, torn files).
* **Catalog**: the **real** `gguf_fingerprints.json` (24 entries,
  `_roles` meta table skipped) and sources fixtures from the tree;
  the scan decisions (complete/missing/custom/basename).
* **Serving**: the mock lifecycle (plan, spawn, health, chat,
  stream — burst-delivered SSE included —, status, stop, the
  `--api-key-env` contract, the `ok:false` and `serving:false`
  reply shapes).

## What is deliberately not here (the follow-up lanes)

1. **Native execution** of the Strata families on our runtime — the
   reader + codec layer this crate ships is the prerequisite; the
   `qwen4exp` graph (Gated-DeltaNet + gated attention 3:1 layers)
   is the natural first target, reusing our `swa`/`moe`/`mtp`
   crates; Inkling's looped MoE is the looped-research on-ramp.
2. **The zstd `.strata` manifest** (Section 0): a pure-Rust zstd
   decoder is its own project; the container, the expert directory
   and the expert bodies parse without it.
3. **IQ1/IQ2/IQ3 dequantizers** (block math + identification ship;
   the grid codebooks of `ggml-common.h` part 2 are the port).
4. **The Strata extras** we already own analogues of: MTP draft
   layers (our `deepinfer-mtp`), the Loop/looped adapter (our
   looped lane — `RESEARCH-LOOPED-EBM.md`), NVFP4 GPU kernels (our
   `deepinfer-gpu`), and the settings registry (our env surface).
5. **XPool's KV-pool ideas onto MFlashKV** — see `XPOOL.md`.

## Sources

`github.com/Niko1221/Strata` @ v0.2.28 (shallow clone, Dec 5 2026):
`AGENTS.md`, `docs/AI_REFERENCE.md` (families, hardware, APIs),
`terminal/strata_cli/launch/cmd.py` (the machine-mode JSON), the
`strata scan` / `model_scan.py` contract, `terminal/data/*`
(fixtures), `engine/include/strata/quant/sk_codecs.hpp`,
`strata-quant-common.h`, `engine/src/quant/dequant.cpp` +
`sk_codecs.cpp` (the reference dequantizers), `engine/include/
strata/artifact/{strata_reader,strata_layout,gguf_reader,model_family,gguf_split}.hpp`
(the container contracts), `engine/src/artifact/strata_reader.cpp`,
and the release notes of v0.2.28. MIT-licensed tree; nothing copied
verbatim — every format was re-derived from its definition and
validated against the fixtures above.
