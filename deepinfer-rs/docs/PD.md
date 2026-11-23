# Prefill/decode disaggregation (P2-11)

This document describes DeepInfer-rs's P/D disaggregation layer: the
page-granular KV transfer protocol, the serving roles, the failure
model and the deployment topologies — the layer SGLang builds on
NIXL/Mooncake and vLLM exposes through its P/D connectors,
re-implemented as a zero-dependency Rust crate (`deepinfer-pd`) plus
engine integration.

Status: **implemented and tested, with on-the-fly streaming and
multi-peer routing** (CPU-golden parity pinned by tests; GPU
paged-path hooks device-gated, hardware bring-up pending).

---

## 1. Why disaggregate

A monolithic serving engine interleaves prefill (compute-bound,
latency-spiking) and decode (bandwidth-bound, latency-sensitive) on
the same accelerator. At rack scale the interference is the dominant
tail-latency source, which is why the industry moved to
disaggregated roles: prefill instances compute KV, decode instances
own the token loop, and the KV state moves between them
(Mooncake/Kimi, DistServe, SGLang's and vLLM's P/D connectors).

Below rack scale colocation remains fine (the market data in
`NEXT-UPGRADES.md`), which is why this landed *after* the P0/P1
throughput work and why it degrades gracefully: **a disaggregated
deployment is never less available than the monolith** — every remote
failure path falls back to a local prefill.

## 2. Architecture

```text
 decode-role process                        prefill-role process
 (user-facing HTTP)                         (KV producer, ops-only HTTP)
 ┌────────────────────────┐                 ┌─────────────────────────┐
 │ coordinator            │                 │ coordinator             │
 │  park prompt ──────────┼── Submit ──────▶│  admit as prefill-only  │
 │  (inflight-capped)     │                 │  request (its own radix)│
 │                        │                 │                         │
 │ engine thread          │                 │ engine thread           │
 │  branch (0): import ───┼─◀ Unit(0..n) ───│  prompt_complete:       │
 │  pages/snapshot +      │◀─ Anchor ───────┼─  export chain ─────────┼─▶
 │  sample from anchor    │◀─ Commit ───────┼─  (StopReason::         │
 │  then normal decoding  │                 │     Transferred)        │
 └────────────────────────┘                 └─────────────────────────┘
```

Two transfer timings exist:

* **On-the-fly streaming** (the GPU paged engine, default): every
  prefill chunk that finalizes complete 64-token blocks ships them
  immediately — the engine thread enqueues units on a per-connection
  **shipper** (a bounded FIFO + drain thread, `deepinfer_pd::PdShipper`),
  so block N's socket write overlaps chunk N+1's compute — the
  Mooncake/NIXL-style overlap. The prompt's completion seals whatever
  remains plus the anchor and the commit. A block-by-block stream
  produces **byte-identical units** to a transfer-at-completion export
  (pinned by a device golden), so the two timings are interchangeable
  on the wire.
* **Transfer-at-completion** (the CPU snapshot engine, and any
  non-streaming engine): the whole chain ships from the
  prompt-completion hook, exactly as before.

Layering (each layer is independently testable, no device needed):

| Layer | Crate | What it owns |
|---|---|---|
| Protocol | `deepinfer-pd` | framing, geometry handshake, KV units, messages, session state machines, transports (TCP / Unix / in-memory duplex) |
| Engine adapters | `deepinfer-runtime` | the CPU snapshot wire codec (`pd_wire`) and the GPU paged export/import (`serve_pd_export` / `serve_pd_import` over the L2-blob layout) |
| Serving roles | `deepinfer-server` | `TokenEngine` P/D surface, coordinator parking/admission, the engine's import branch and export hook, config/metrics/HTTP gating |

### 2.1 The wire

Frames are `u32 LE length + payload`, capped (default 256 MiB), every
vector length-prefixed and bounds-checked — the same hostile-input
posture as the HTTP parser. All scalars little-endian.

The handshake (`Hello`/`Welcome`) exchanges **engine geometries** —
the exact cache layout (`Paged { page_tokens, layers, row_bytes[5·L],
ring_bytes, cross_layers }` for the GPU engine, `Snapshot { n_self,
n_cross, head_dim, hidden, swa_window }` for the CPU oracle) — and a
mismatched pair refuses the link before any request flows. A KV unit
that disagrees with the negotiated geometry is a protocol error,
never a silent cache corruption.

### 2.2 The KV units

One currency, two engine-shaped forms:

* **`PagedBlock`** — one 64-token block of the GPU paged pools: the
  five pool byte-slices per layer, the `k_sf` scale segment closing
  inside the block, the block's tokens (collision guard) and, on the
  final block, the SWA-ring snapshot (the restore endpoint). This is
  *the same layout* the host-memory L2 tier spills — one format for
  radix nodes, L2 blobs and transfers.
* **`Snapshot`** — the CPU golden engine's whole-prefix snapshot
  (exact f32 KV shadow rows, DSA indexer rows, SWA rings). This is
  the bit-exact oracle: a transfer round-trip is pinned
  bit-identical to a local prefill, which is what makes the whole
  disaggregated stack testable in CI without a GPU.

### 2.3 The anchor

The prefill role ships the prompt's final forward result — logits
`[vocab]` + residual hidden `[hidden]` — with the commit. The decode
role samples its first token from those logits **with its own sampler
and grammar** (sampling policy stays at the decode side, exactly as
in the monolithic engine) and seeds DSpark drafting from the hidden
row. When the transferred chain covers the whole prompt (a
block-aligned prompt on the GPU engine; always on the CPU engine) the
decode side runs **zero local prefill compute**; otherwise it
prefills only the sub-block suffix locally.

## 3. Failure model (all paths tested)

| Failure | Behavior |
|---|---|
| Prefill role at capacity | `Rejected` → decode side **re-routes to a surviving peer** when the fleet has one, else admits locally |
| Worker/transfer failure | `Abort` → re-route if a peer remains, else local admission |
| Link death (EOF, reset) | the dead link's parked prompts re-route or fall back; the link never resurrects |
| Whole fleet down at submit | the prompt is served locally (a counted fallback — availability never depends on the links) |
| Request cancelled mid-prefill | decode side sends `Abort`; the prefill role stops shipping (no unsolicited units) |
| Streaming export failure (per request) | the request is poisoned: the shipper sends a clean `Abort` **ordered after every unit already enqueued**; the link and other requests survive |
| Prefill-role request fails without a transfer | the reap hook aborts through the shipper so the decode side never waits forever |
| Protocol violation (duplicate unit, unknown request, ...) | the link dies cleanly; everything pending falls back |
| Decode-role HTTP abort while parked | cancels at its peer; the subscriber gets `Finish::Aborted` |

Re-routing is bounded (at most one hop per peer) and idempotent — a
request that has already visited every peer admits locally instead of
ping-ponging. Link-local request ids may repeat across a fleet drained
by one prefill role, so the role's scheduler assigns its own ids and
joins them through its `link_ids` map (the re-routed twin of a
mid-flight request coexists safely).

## 4. Deployment

The same binary, three roles:

```bash
# monolithic (default)
deepinfer-server --tiny --port 8080

# prefill role: KV producer; HTTP stays up for /health, /metrics,
# /admin — generation answers 503 with the role hint
deepinfer-server --tiny --port 8081 --pd-role prefill \
    --pd-listen tcp://10.0.0.2:9310

# decode role: user-facing; routes prompts across the prefill
# fleet (comma-separated; least-loaded, re-route on failure)
deepinfer-server --tiny --port 8080 --pd-role decode \
    --pd-peers tcp://10.0.0.2:9310,tcp://10.0.0.3:9310
```

Configuration: `--pd-role/--pd-listen/--pd-peer/--pd-peers/--pd-max-inflight`
flags, the `pd_role`/`pd_listen`/`pd_peer`/`pd_peers`/`pd_max_inflight`
config keys, or `DEEPINFER_PD_ROLE` / `DEEPINFER_PD_LISTEN` /
`DEEPINFER_PD_PEER` / `DEEPINFER_PD_PEERS` / `DEEPINFER_PD_MAX_INFLIGHT`
environment overrides. A `--pd-peers` list takes precedence over
`--pd-peer`; peers that refuse to connect are skipped with a warning —
the fleet serves as long as one peer answers (zero peers is fatal).

Transports: `tcp://host:port` (default), `unix:///path` (same-host
fast path). The in-memory duplex carrier is the embedded topology —
two engines in one process — and the test harness.

### Metrics

`deepinfer_pd_submissions_total`, `deepinfer_pd_transfers_total`,
`deepinfer_pd_transfer_tokens_total` (prompt tokens served from
imported chains), `deepinfer_pd_fallbacks_total`,
`deepinfer_pd_stream_units_total` (KV units shipped on-the-fly while
the producing chunk was mid-prompt), `deepinfer_pd_reroutes_total`
(requests handed from a failed peer to a surviving one),
`deepinfer_pd_links_total`, `deepinfer_pd_inflight` (gauge).

## 5. What the tests pin

| Test | Invariant |
|---|---|
| `pd_disaggregated_matches_monolithic` | greedy stream through a decode+prefill pair over the duplex link == monolithic engine on identical weights; PP radix-hits repeated prefixes |
| `pd_rejection_falls_back_locally` | zero-capacity prefill role → `Rejected` → local admission; identical output; `pd_fallbacks` counted |
| `pd_link_death_falls_back_and_stays_local` | link shutdown → later prompts admit locally and match; imported prefixes remain locally reusable |
| `pd_spec_decode_parity` | DSpark speculative decoding rides the transferred anchor; stream matches the monolithic spec path |
| `pd_on_the_fly_streams_blocks_as_chunks_complete` | a mock block-streaming engine over a 3-page chunked prompt: units ship mid-prompt (`pd_stream_units` = the chunk's blocks), exported ranges partition `[0, total)` exactly once, blocks import in order, sub-page prompts abort cleanly per-request (the link survives), and the greedy stream matches the monolith |
| `pd_multi_peer_routes_and_reroutes` | a two-peer fleet: concurrent submissions spread (one per peer), a link death mid-prefill re-routes the parked request to the survivor (`pd_reroutes` = 1, no fallback), and an all-dead fleet serves locally |
| `prefill_role_gates_generation` | generation endpoints 503 in the prefill role; health/metrics live |
| `deepinfer-pd` suite (35 tests) | codec roundtrips, hostile frames, geometry refusal, session protocol violations, cancel/reject/abort paths, TCP loopback link, **shipper ordering/flush/abort semantics** |
| `runtime::pd_wire` | snapshot encode/decode restores bit-identically; every truncation of a valid payload fails closed |
| `runtime::serve_pd_export_import_roundtrip` (device-gated) | GPU paged export/import: block-aligned prompts adopt fully, non-aligned prompts restore full blocks + local tail prefill reproduces cold-prefill logits |
| `runtime::serve_pd_streamed_export_matches_whole` (device-gated) | a block-by-block `serve_pd_export_from` walk is **byte-identical** to the whole-prompt export (the streaming contract), and the streamed chain imports identically |

## 6. Follow-ups (tracked in `NEXT-UPGRADES.md`)

* **NVLink/NIXL-class transports**: the `PdStream` split halves are
  the seam; a GPUDirect-style carrier slots in without touching the
  protocol, the roles or the shipper (the drain thread is exactly
  where a zero-copy path would replace the socket write).
* **Transfer chunking for very long prompts on the CPU snapshot
  path** (today one unit per prompt; the paged path is already
  block-granular and streams).
* **Cost- and topology-aware routing**: the router is least-parked +
  round-robin today; a fleet spanning hosts could weigh transfer
  bytes and queue depth per peer.
