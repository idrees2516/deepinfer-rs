# deepinfer-rs ratchet ledger — Qwen4-35B-A3B out-of-core on the InstaBox sandbox

Methodology: one variable per run, same prompt ("Give three tips for
staying productive while working from home.", 23 chat tokens), `--max 24`,
ctx 1024, pages 1000 MiB / experts 700 MiB / rows 32 MiB, greedy. Every
row cites its binary's change set. Wall-clock includes load; the tok/s
line is the runner's own generation-phase number.

| # | change set | wall | tok/s | reads (MiB) | expert hits/misses | notes |
|---|---|---|---|---|---|---|
| 0 | baseline: portable SSE2 codegen, plain LRU slabs, 96 MiB prefill expert budget | 314.6 s | 0.076 | 28 130 | 45120/0 | decode 100 % slab hits; CPU ~49 % (1 core); prefill I/O dominated |
| 1 | + target-cpu=native, lane-16 dot kernels (AVX-512/ymm) | 322.5 s | 0.074 | 28 286 | 45120/0 | no wall change — pure I/O bound at this stage (216 s of reads at ~130 MB/s) |
| 2 | + single-flight slab reads (fixes compute/prefetch double-read), heat-aware second-chance slab eviction, 384 MiB prefill expert budget | 297.9 s | 0.081 | 23 589 | 45120/0 | reads −4.7 GiB; still ~1.5x the per-layer union (budget under union) |

Techniques adopted this session (from agnt-gg/silicon-shaped-llm,
jesdga95/basalt, Nikko1221/Strata, lukaszgawenda.com benchmarks):
machine-code kernels via target-cpu=native + lane-16 dot (silicon-shaped
"bare-metal" methodology translated to safe Rust), single-flight expert
fetches + set-assoc-style row cache (basalt ple_reader), adaptive draft
depth with probes and cost EMAs (basalt spec/draft_policy + controller),
B=2-first draft preference (silicon-shaped MTP-1 lossless verify),
prefill expert-union budget sizing (basalt resident-experts).
