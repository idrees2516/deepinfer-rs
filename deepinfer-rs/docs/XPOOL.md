# XPool → MFlashKV: the multi-tier KV-pool paper mapped onto our lane

> The companion note to `STRATA.md` for the second source of the
> integration brief ("see this paper,
> [arXiv:2612.05921](https://arxiv.org/abs/2612.05921) — but more
> focus on Strata"): **XPool: A Zero-Redundancy, Near-Zero-Overhead
> Multi-Tier KV Pool for Sparse-Attention LLM Serving** (Donghua
> Jiang, Yuqing Yang, Yangjia Hu, Wei Liu, Kai Liu, Jianchen Zhu).
> What follows is the mapping of the paper's mechanisms onto our
> `m4` crate's MFlashKV (the KV memory plane of the M4 paper port,
> `paper/m4.txt` §3.3), and the seam we should build when we build
> it. Everything attributed to the paper comes from its abstract and
> listing (the full text was unreachable at research time — the
> mechanism names are the paper's own; the mapping to our code is
> ours).

## The claim, and why it is our problem too

Native sparse attention (DSA/MSA2 lineage) cuts *compute* but still
retains the **full KV history** — the KV pool, not the math, becomes
the capacity limit, and GPU HBM fills long before long-context
decoding can use the compute it has. Existing offloaders are
**GPU-as-Cache**: whatever the GPU holds is a *duplicate* of a host
DRAM copy, so adding HBM adds speed but no capacity. XPool proposes
**GPU-as-Capacity**: at steady state, **each KV entry lives in
exactly one tier**, so the pool's capacity becomes `C + G` (host
DRAM + HBM) and scales linearly with HBM. Their measured results:
up to **3.44× active decode batch size and 62.6% higher throughput**
over GPU-only serving, **1.46× concurrency and 2.51× throughput**
over SGLang + HiSparse, and **+14% throughput from the PCIe manager
alone** — in a prefill/decode-disaggregated sparse-attention
serving stack.

This is precisely MFlashKV's problem statement (m4.txt §3.3): our
SSD tier + 4 KiB pages + HBM slot cache + planner + async prefetch
exist so that "what does not fit the card sits in RAM or is read
from the SSD (slower)" rather than refusing the context. XPool is
the strongest published formulation of the *placement* half of that
design, and it is written for exactly our attention family (sparse
attention with a token-level manager).

## The mechanisms, mapped

| XPool mechanism (the paper's names) | The MFlashKV surface it maps onto | The seam |
|---|---|---|
| **Zero-redundancy steady-state placement** (GPU-as-Capacity: each entry has one home tier; capacity `C → C + G`) | The planner's placement policy: today the slot cache mirrors pages (the cache lane); the placement lane should hold *one home per page* — an HBM slot is a *home*, not a copy, and DRAM holds only what HBM evicts | A placement invariant on the page table: `every live page has exactly one home tier` (HBM \| DRAM \| SSD), with the promotion/demotion path owning the handoff — the property to test is "no page is mapped twice at steady state" |
| **Token-Level KV Manager** (in-graph: per-token placement, not per-request) | Our 4 KiB pages already track tokens (suffix-position causality — `paper/m4.txt`'s own geometry); the planner currently works at page granularity | Per-token heat accounting inside the page table (a page's hot fraction drives its tier), replacing the all-or-nothing page placement |
| **Prefill-heat placement** (hot prefixes land on HBM at prefill time) | The HBM slot cache's admission path | The planner's prefill phase should *place* (not copy) the pages the prompt's locality predicts hot — the same information our prefix cache already computes for reuse |
| **Bucket-based eviction** (evict in groups, not per-entry, to keep the PCIe manager's transactions long) | The slot cache's eviction | Batch-eviction queues keyed by the SSD tier's page groups — our 4 KiB pages are the natural bucket; the SSD tier's write-back unit should be the bucket, not the page |
| **MoE-window exchange** (KV windows exchanged in step with the MoE expert windows) | The `deepinfer-moe` expert windowing (our EPLB/expert-window work) | Couple the KV pool's promotion window to the expert activation window — the two already share a schedule in the M4 paper's serving stack |
| **Local resolution-attention fusion** (fusing re-resolution with the local attention pass) | The lightning indexer's re-resolution step (CSA2/MSA2 select-then-attend) | Fuse the "resolve tier→resident" step into the attention kernel's prologue instead of a separate gather pass — the same fusion DSA2 applies to indexer lookups |
| **PCIe Manager: pause-gated, chunked, dual-stream ingestion** (urgent writebacks isolated while RDMA continues) | The SSD tier's async prefetch streams | Two ingestion lanes (urgent/deferred) with a pause gate on the urgent one; chunking at the bucket size (above). The +14% is the headroom for a scheduler-aware, not round-robin, SSD reader |
| **Prefill-decode disaggregation** (the pool spans the fleet, not one GPU) | `deepinfer-pd` (our P/D plane) + the tessera KV handoff frame (`deepinfer-tessera::kvhandoff`) | The zero-redundancy invariant must hold *across* the P/D boundary — the handoff frame's kept-rows descriptor is where the receiving side's placement decisions begin |

## The lane we should build (and when)

Not this batch — the Strata lane above is the deliverable of this
cycle — but the first move is small and self-contained, in the `m4`
crate:

1. **A placement policy surface** in `mflashkv`: an enum of homes
   (`Hbm`, `Dram`, `Ssd`) on the page table's entries plus a
   planner trait (`place(page, heat) -> Home`) — the invariant (one
   home per live page at steady state) as a property test.
2. **Bucket eviction** on the SSD write-back path (page-group
   queues; the write-back unit becomes the bucket).
3. **Two ingestion lanes** on the SSD reader (urgent/deferred, the
   pause gate), measured against the current single stream — the
   +14% figure is the thing to beat.

The rest of XPool (the in-graph Token-Level Manager, the fusion of
re-resolution with attention) lands with the M4 serving engine
itself, when the `m4` crate becomes the serving target of the
Strata families' native lane (see `STRATA.md`'s follow-ups: the
`qwen4exp` graph and our runtime share the sparse-attention
lineage, so the same KV-pool plane serves both).

## Sources

* arXiv:2612.05921 — the abstract and listing (the mechanism names,
  the `C + G` capacity model, the measured results). The full text
  was unreachable at research time; nothing beyond the abstract is
  attributed to the paper.
* `paper/m4.txt` §3.3 — MFlashKV (the 4 KiB paging / SSD tier / HBM
  slot cache / planner / async prefetch design this maps onto).
* `docs/ENGINES-2026.md` §1 — the serving stack this pool would
  front (our native + foreign lanes).
