# Tessera interop: any model on any hardware

[Tessera](https://github.com/kindlingai/tessera) is a multi-platform
Rust inference engine — Metal (Apple), ROCm (AMD), CUDA (NVIDIA) and
CPU backends — positioned as "an engine to build engines": model
*descriptions* trace to a typed graph IR (versioned JSON form),
lowering rules compile the graph per backend, and a run crate executes
the plan. This document specifies how DeepInfer connects to it, so
one deployment can serve *any kind of model on any hardware* while
keeping everything our stack owns on the platforms it targets
natively.

Both engines are single-language Rust; the integration is
**contract-first**: our side implements documented JSON and wire
forms (no tessera code linked into the workspace — the
zero-dependency rule holds), and a standalone bridge validates those
contracts against the real tessera code on demand.

```
                    ┌──────────────────────────────────────────┐
                    │  DeepInfer server (our HTTP surface)    │
                    │  /v1/chat/completions   /v1/completions │
                    └───────┬─────────────────────┬────────────┘
              native model │                     │ foreign model
              (DeepSeek-   │                     │ (recipe / hf: / path)
               lineage)    ▼                     ▼
                    ┌──────────────┐       ┌─────────────────────┐
                    │ our engine   │       │ tessera sidecar     │
                    │ cudarc CUDA  │       │ (managed process,   │
                    │ + CPU golden │       │  OpenAI API, SSE)   │
                    └──────┬───────┘       └─────────┬───────────┘
                           │ prefill (KV)           │ any tessera model,
                           ▼                         │ any backend:
                    ┌──────────────┐       ┌─────────▼───────────┐
                    │ KV hand-off  │──────▶│ tessera decode peer │
                    │ (portable    │       │ Metal / ROCm / CPU  │
                    │  frames)     │       │ (kept-row pages)   │
                    └──────────────┘       └─────────────────────┘
```

Three bridges, one per axis:

| Leg | Direction | Crate modules | What it buys |
|---|---|---|---|
| A. Graph bridge | our models → tessera IR | `config_map`, `manifest`, `scripts/tessera-bridge` | our DeepSeek-lineage checkpoints run via tessera-lower on Metal/ROCm/CPU/CUDA |
| B. Model bridge | tessera's model zoo → our API | `route`, `sidecar`, server `tessera` proxy | any tessera recipe (Qwen, GLM, Gemma, flux, `hf:*`) served under our OpenAI API |
| C. KV hand-off | our prefill → tessera decode | `kvhandoff` | heterogeneous P/D: prefill on our CUDA path, decode on a tessera backend |

---

## Leg A — the graph bridge (our models, any hardware)

### Mapping

`deepinfer_tessera::config_map::map_model_config` maps our
`ModelConfig` (HF-style `config.json`) onto the tessera MLA model
description family (`tessera-models/src/mla.rs::Config` — DeepSeek
style: absorbed MLA, optional lightning-style indexed keys, MoE):

| Ours (`ModelConfig`) | Tessera (`mla::Config`) | Value (V4.1) |
|---|---|---|
| `vocab_size` | `stack.vocab` | 129 280 |
| `hidden_size` | `stack.hidden` | 4096 |
| `n_self_layers` | `stack.layers` | the self-decoder split (see coverage) |
| `n_heads` | `stack.heads` | — |
| `head_dim - rope_dim` | `stack.head_dim` (V width) | 448 |
| `moe.intermediate` | `stack.ffn` (per-expert width) | — |
| `rope_dim` | `rope` | 64 |
| `head_dim - rope_dim` | `nope` (per-head unrotated key) | 448 |
| `head_dim - rope_dim` | `latent` (token-level compressed) | 448 |
| `q_lora_rank` | `q_latent` | 1536 |
| `rope_base` | `rope_theta` | 10000 |
| `moe.num_routed` / `num_activated` | `experts` / `top_k` | 256 / 8 |
| router semantics (noaux-tc, renormalized sigmoid) | `route_scale` = 1.0 | — |
| `dsa.{num_heads, head_dim, topk_tokens}` | `index.{heads, dim, keep}` | 64 / 112 / 2048 |
| `rms_eps` | `eps` | — |
| dense layers | `dense_layers = 0` | all layers routed |

Geometry rationale: our single 512-wide absorbed per-head row
(448 latent + 64 interleaved rope) maps to their per-head key
`nope + rope` and value `head_dim` split; the traced graph's 96 Rope
stages use **Adjacent pairs** (elements `2j, 2j+1`) — the interleaved
layout our V4.1 rows use, so no re-pairing is needed.

### Coverage

`map_model_config` returns a per-feature coverage report — the
contract for what the bridge guarantees (statuses: **covered**,
**approximated** — runs with a documented fold or analogue — and
**pending** — dropped, stays native). Live report from the bridge run
over the V4.1 defaults:

* **Covered**: embedding + final norm + LM head; the MLA input
  geometry (`q_a/q_b/kv_a/kv_norm` bind one-to-one); interleaved
  RoPE (Adjacent pairs, pinned by the emitted graph).
* **Approximated**: the per-head key/value split (same bits, other
  tiling); the grouped output-LoRA (`wv_proj` × `wo_proj`, 8 groups ×
  rank 512) needs an offline fold into their single per-head
  `o` matrix — `W_o = wo_proj · wv_proj` recovered per head, the
  absorbed-MLA recovery of arXiv:2412.04403; the DSA lightning
  indexer maps its shape (heads 64 × 112, keep 2048) but not its
  conv cascade, lightning-quant blocks or per-block pre-selection
  (indexed-keys *family* match); MoE group routing (`group_size > 1`)
  and noaux-tc selection-only bias semantics are weights-prep
  notes.
* **Pending**: `attn_sink` (their `Attend` op carries sinks; the
  description declares none); the **YOCO cross-decoder** (their
  family is a dense+MoE stack; cross-attention into the last self
  layer's cache and the SWA ring need an upstream description — the
  bridge maps the self-decoder stack today); the MTP module (our
  DSpark speculation stays native; their `speculate` crate drafts
  from its own target description); the V4.1 FP8/FP4 packed KV row
  formats (bf16 kept rows bind today).

### Weights binding

`deepinfer_tessera::manifest` emits the binding table: for every
tessera description path (dotted `PathSeg` form, e.g.
`body.attn.3.q_b`) our checkpoint candidate names (the same
HF-style names `deepinfer_runtime::loader` accepts), both shapes,
and the binding rule — `direct` (transposed read), `split` (our fused
`w_gate_up` splits into their separate `gate`/`up`), `fold` (offline
weight-prep, formula in the note), `ones` (V4.1 carries no Q-norm;
identity), `blocked` (the DSA indexer reads a different basis — ours
scores from the residual stream, theirs from the q-LoRA latent).

### Running it

```
git clone --depth 1 https://github.com/kindlingai/tessera.git ../tessera-src
scripts/tessera-bridge.sh                    # V4.1 defaults
scripts/tessera-bridge.sh --config config.json --max-context 131072
```

The bridge (a standalone crate: `scripts/tessera-bridge/`) runs
**our** mapping against the **real** tessera tracer and verifier,
then emits into `scripts/tessera-bridge/target/tessera-bridge/`:
`graph-forward.json`, `graph-step.json` (the tessera v4 JSON form —
the artifact `tessera-lower` → per-backend rules → `tessera-run`
consumes), `tessera-mla-config.json` and `weights-manifest.json`.

Live-validated (this checkout, Nov 2026): forward graph **2264 nodes,
531 weights, 22 dims, hash `1e1eb9176a302785`**; step graph 2507
nodes, hash `7a8954161a5db6c8`; both pass tessera's own verifier.
Op mix: 409 Matmul, 553 Row (norms/RoPE/activations), 552 View, 145
Select, 24 Attend, 24 Mix, 24 Mask. Any upstream tessera change that
breaks the description contract fails the bridge, loudly.

---

## Leg B — the model bridge (any model, our system)

### Routing

`deepinfer_tessera::route` decides the engine per model spec ×
hardware:

| Model spec | Hardware | Route |
|---|---|---|
| native | NVIDIA | native (FlashMLA/tcgen05 path) |
| native | AMD / Apple / CPU | tessera `Rocm` / `Metal` / `Host` |
| native + non-NVIDIA P/D peer | NVIDIA | hybrid P/D (Leg C) |
| `hf:owner/name`, `tessera:recipe`, path | any | tessera on the host backend |

The builtin recipe catalog mirrors tessera's embedded catalog
(`qwen3-0.6b`, `qwen3.8-27b`, `gemma-4-e4b`, `embeddinggemma-2`,
`flux2-klein` with their aliases), so `tessera:qwen 0.6b` normalizes
at configuration time; unknown recipes fail before a process spawns.
`detect_host()` (PCI vendor ids, Apple target) is advisory — explicit
configuration overrides it.

### The sidecar and the proxy

The server takes a `tessera` config section:

```json
{
  "tessera": {
    "binary": "tessera-serve",
    "model": "qwen3-0.6b",
    "route_all": false,
    "ready_timeout_secs": 120
  }
}
```

Env overrides: `DEEPINFER_SERVER_TESSERA_MODEL` (alone enables the
proxy), `_BINARY`, `_ROUTE_ALL`, `_PORT`. At startup the server spawns
`tessera-serve --model <model> --host 127.0.0.1 --port <probed>`,
waits for `/health` (bounded; a dead or wedged child fails startup
and is reaped), and keeps it for the process lifetime (killed on
drop). Requests whose `model` field names the sidecar's model — or
every request, under `route_all` — proxy to it: the OpenAI-shaped
body passes through verbatim, non-streaming answers map to plain
`200` JSON, streaming answers relay **incrementally** (each sidecar
SSE event becomes one of our SSE events as its chunk lands,
`[DONE]` last), and sidecar failures surface as `502` with the
OpenAI error shape. Native-model requests, `/health`, `/v1/models`,
`/metrics` and `/admin` are served exactly as before; a P/D
prefill-role server still answers generation with its 503 role hint.

Feature semantics on proxied models: grammar-constrained sampling,
DSpark speculation, EPLB, prefix caching and P/D disaggregation are
native-engine features and do not apply to sidecar-routed requests
(sampling parameters pass through as far as the sidecar's OpenAI
surface accepts them).

### Lifecycle contract

`deepinfer_tessera::sidecar` pins the process contract the real
`tessera-serve` must satisfy: `--model/--host/--port` flags (their
`--port-file` is the upstream-blessed alternative for ephemeral
ports), a `GET /health` that answers 200 once listening, OpenAI
routes `/v1/chat/completions` and `/v1/completions` with SSE
streaming under `Transfer-Encoding: chunked`. The mock sidecar
(`mock-tessera-serve`, a crate binary) implements the same contract
with canned answers — the lifecycle and proxy tests run against it
end-to-end (spawn, readiness, both request modes, streaming relay,
kill-on-drop, startup failure), so no tessera checkout is needed in
CI.

---

## Leg C — the KV hand-off (heterogeneous P/D)

`deepinfer-pd` streams KV pages between *our* engines assuming both
sides run our runtime's internal row encodings. The hand-off format
(`deepinfer_tessera::kvhandoff`) wraps one page in a self-describing
frame every peer can lay out:

```
"TKV1" u8-version page-tokens token-ids... layer-count
  per layer: pool-count
    per pool: kind u8, row-bytes, byte-length, bytes
  final-block flag: ring-snapshots... (cross layers)
```

Validation mirrors the P/D unit decoder (geometry-checked against
`EngineGeometry::Paged`, caps on tokens and pools) and the frame
round-trips back into a native `KvUnit`. The tessera-side mapping is
the kept-rows descriptor — per layer, the `kv` pool **is** the
absorbed `latent + rope` row source (`row_width` = the model's
`head_dim`, `row_bytes` = the element packing: 1024 bf16, or the
V4.1 packed 528 FP8 / 288 FP4 rows); `kept_descriptor(head_dim)`
emits the JSON descriptor a tessera decode peer's page ingestion
needs. The DSA indexer pools (`k_raw`, `k_norm`, `k_u8`, `feat`) ride
along for native peers and are marked pending on the tessera side
(they unblock with the same upstream work as the DSA indexer in Leg
A).

Flow: `route` returns `HybridPd { prefill: Native, decode: Tessera }
` when a native model runs on NVIDIA with a non-NVIDIA P/D peer —
our server prefill produces pages (`serve_pd_export*`, the P2-11a
on-the-fly shipper), the hand-off frames them portably, and the
tessera peer's decode loop reads the kept rows.

---

## Testing and validation

| What | How |
|---|---|
| Config mapping + coverage | CPU goldens over the V4.1 defaults, JSON round trips, rejection paths |
| Weights manifest | completeness (per-layer binding sets), fold/split/ones rules, JSON round trips |
| Routing matrix | golden tests over spec × hardware × options, alias resolution, config-time recipe errors |
| KV hand-off | round trips against `EngineGeometry::Paged`, packed-row descriptors, malformed/truncated frames rejected |
| Sidecar lifecycle | live child process (the mock sidecar) — spawn, readiness, chat, incremental SSE, kill-on-drop, dead-binary failures |
| Server proxy | end-to-end server tests: model-matched routing, native passthrough, `route_all`, SSE relay, startup failure |
| Description contract | the bridge run over the real tessera tracer + verifier (this document's numbers) |

Nothing here requires a GPU (the same auto-skip rule as the device
goldens); the bridge needs a tessera checkout, only.

## Roadmap

1. **Weights-prep tool** — materialize the Leg A folds: the grouped
   output-LoRA fold, the fused `w_gate_up` splits, the noaux-tc
   routing notes; then bind a real V4.1 checkpoint into
   `tessera-interp` for a logits-parity golden against our CPU
   engine.
2. **YOCO cross-decoder upstream** — a description form for
   cross-attention into another layer's kept cache + a windowed local
   ring (their `Attend`/`Mask::Back` already express the ops; the
   description family does not).
3. **Tessera-side page ingestion** — the decode peer that reads
   hand-off frames into its kept-row pages (descriptor-driven).
4. **DSA indexer parity** — either an upstream description reading
   the residual stream, or our conv-cascade/quant blocks as a guest
   recipe module (their `tessera-guest` ABI).
5. **Packed KV rows** — FP8/FP4 kept-row dtypes on the tessera side.
