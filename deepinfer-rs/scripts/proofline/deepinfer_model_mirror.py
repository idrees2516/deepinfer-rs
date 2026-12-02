"""DeepInfer engine-faithful torch mirror — the model baseline for
Proofline trace attribution.

Builds a `torch.nn.Module` whose forward is the *same mathematics* the
DeepInfer engine executes for one decode step (or one prefill chunk) of
the DeepSeek-V4.1-Flash absorbed form, on `meta` tensors (zero VRAM,
zero mutation of caller weights):

* self layers: RMSNorm -> `kv_a` (d -> 512) + `q_a` (d -> q_lora) ->
  `q_b` (q_lora -> n_heads x 512) -> absorbed attention over the cached
  c rows (K = the full 512-wide row, V = the full absorbed row, the
  engine's `flash_mla` form) -> grouped `wv` + `wo` (the multi-group
  o-LoRA) -> RMSNorm -> top-8 MoE + shared expert (static expert
  selection: the router's top-k is data-dependent, its *shape* is not);
* cross layers: RMSNorm -> `q` (d -> n_heads x 512) -> cross-attention
  over the windowed last-self-layer cache -> `o` -> RMSNorm -> MoE;
* final RMSNorm -> `lm_head`.

The mirror matches the Rust roofline ledger
(`crates/runtime/src/roofline.rs`) op-for-op: `attribute_from_profiler_trace`
compares the trace's per-op kernel times against the canonical floor of
this module, so the buckets mean exactly "the engine's schedule vs the
same mathematics' fused floor".

Documented simplifications (all shape-preserving, value-independent):

1. every self layer attends the *same* input cache tensor (per-layer
   caches are a constant factor: identical shapes, FLOPs and bytes);
2. the DSA indexer's top-k selection is replaced by a static budget
   slice (`c_cache[:, :budget]`) — the indexer's own executed work is
   real work above the mathematical floor and lands in the trace's
   kernel-time side, exactly where the attribution's
   kernel-microefficiency bucket accounts for it;
3. MoE expert selection is static (the first `top_k` experts).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


class MirrorMoe(nn.Module):
    """Top-`top_k` routed + `n_shared` shared experts, SwiGLU."""

    def __init__(
        self,
        d: int,
        de: int,
        n_experts: int,
        top_k: int,
        n_shared: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.top_k = top_k
        self.n_shared = n_shared
        self.router = nn.Linear(d, n_experts, bias=False, dtype=dtype)
        # (out, in) per expert: gate+up (2de, d), down (d, de).
        self.gate_up = nn.Parameter(torch.empty(n_experts, 2 * de, d, dtype=dtype))
        self.down = nn.Parameter(torch.empty(n_experts, d, de, dtype=dtype))
        self.shared_gate_up = nn.Parameter(torch.empty(n_shared, 2 * de, d, dtype=dtype))
        self.shared_down = nn.Parameter(torch.empty(n_shared, d, de, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _r = self.router(x)  # (B, E): the routing scores (data-dependent below)
        out = x.new_zeros(*x.shape)
        for e in range(self.top_k):  # static selection (see module docs)
            gu = F.linear(x, self.gate_up[e])  # (B, 2*de)
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u  # (B, de)
            out = out + F.linear(h, self.down[e])  # (B, d)
        for s in range(self.n_shared):
            gu = F.linear(x, self.shared_gate_up[s])
            g, u = gu.chunk(2, dim=-1)
            out = out + F.linear(F.silu(g) * u, self.shared_down[s])
        return out


class MirrorSelfLayer(nn.Module):
    """Absorbed-MLA self-decoder layer (engine-faithful form)."""

    def __init__(self, shape: dict, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        d, hd = shape["d_model"], shape["d_head"]
        hq, ql = shape["n_q_heads"], shape["q_lora"]
        og, ol = shape["o_groups"], shape["o_lora"]
        self.hq, self.hd, self.og, self.ol = hq, hd, og, ol
        self.attn_norm = nn.Parameter(torch.empty(d, dtype=dtype))
        self.q_a = nn.Linear(d, ql, bias=False, dtype=dtype)
        self.q_b = nn.Linear(ql, hq * hd, bias=False, dtype=dtype)
        self.kv_a = nn.Linear(d, hd, bias=False, dtype=dtype)
        # Grouped o-LoRA: per group of hq/og heads, (heads*hd) -> o_lora,
        # then the concatenated o_lora groups -> d.
        self.wv = nn.Parameter(torch.empty(og, (hq // og) * hd, ol, dtype=dtype))
        self.wo = nn.Parameter(torch.empty(d, og * ol, dtype=dtype))
        self.ffn_norm = nn.Parameter(torch.empty(d, dtype=dtype))
        self.moe = MirrorMoe(
            d, shape["d_expert"], shape["n_routed_experts"], shape["top_k"], shape["n_shared_experts"], dtype
        )

    def forward(self, x: torch.Tensor, c_cache: torch.Tensor) -> torch.Tensor:
        h = _rmsnorm(x, self.attn_norm)
        q = self.q_b(self.q_a(h))  # (B, L, hq*hd)
        # Each layer attends the passed cache (the engine appends its
        # own row per layer; the mirror's cache-identity simplification:
        # identical shapes, FLOPs and bytes — see the module docs).
        c = c_cache
        B, L, _ = h.shape
        T = c.shape[1]
        q = q.view(B, L, self.hq, self.hd).transpose(1, 2)  # (B, hq, L, hd)
        k = c.unsqueeze(1).expand(B, self.hq, T, self.hd)  # the shared row
        v = k  # the engine's absorbed form: V is the full 512-wide row
        scores = torch.matmul(q, k.transpose(-1, -2))  # (B, hq, L, T)
        scores = F.softmax(scores, dim=-1)
        attn = torch.matmul(scores, v)  # (B, hq, L, hd)
        attn = attn.transpose(1, 2).reshape(B, L, self.og, (self.hq // self.og) * self.hd)
        o = torch.einsum("blgh,gho->blgo", attn, self.wv)  # (B, L, og, ol)
        o = o.reshape(B, L, self.og * self.ol)
        o = F.linear(o, self.wo)  # (B, L, d)
        h = x + o
        h = h + self.moe(_rmsnorm(h, self.ffn_norm))
        return h


class MirrorCrossLayer(nn.Module):
    """YOCO cross-decoder layer: cross-attention over the windowed last
    self layer's cache (engine-faithful dense window)."""

    def __init__(self, shape: dict, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        d, hd = shape["d_model"], shape["d_head"]
        hq = shape["n_q_heads"]
        self.hq, self.hd = hq, hd
        self.window = shape.get("cross_attn_window", 512)
        self.attn_norm = nn.Parameter(torch.empty(d, dtype=dtype))
        self.q = nn.Linear(d, hq * hd, bias=False, dtype=dtype)
        self.o = nn.Linear(hq * hd, d, bias=False, dtype=dtype)
        self.ffn_norm = nn.Parameter(torch.empty(d, dtype=dtype))
        self.moe = MirrorMoe(
            d, shape["d_expert"], shape["n_routed_experts"], shape["top_k"], shape["n_shared_experts"], dtype
        )

    def forward(self, x: torch.Tensor, c_cache: torch.Tensor) -> torch.Tensor:
        h = _rmsnorm(x, self.attn_norm)
        B, L, _ = h.shape
        T = min(c_cache.shape[1], self.window)
        k = c_cache[:, :T, :].unsqueeze(1).expand(B, self.hq, T, self.hd)
        q = self.q(h).view(B, L, self.hq, self.hd).transpose(1, 2)  # (B, hq, L, hd)
        scores = torch.matmul(q, k.transpose(-1, -2))  # (B, hq, L, T)
        scores = F.softmax(scores, dim=-1)
        attn = torch.matmul(scores, k)  # (B, hq, L, hd) — the shared row is V
        attn = attn.transpose(1, 2).reshape(B, L, self.hq * self.hd)
        h = x + self.o(attn)
        h = h + self.moe(_rmsnorm(h, self.ffn_norm))
        return h


class DeepinferMirror(nn.Module):
    """The whole engine: n_self self layers, n_cross cross layers, final
    norm + lm_head."""

    def __init__(self, shape: dict, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.shape = shape
        self.budget = shape.get("sparse_attn_kv_budget", 0)
        d, v = shape["d_model"], shape["vocab_size"]
        self.embed = nn.Embedding(v, d, dtype=dtype)
        self.self_layers = nn.ModuleList(
            MirrorSelfLayer(shape, dtype) for _ in range(shape.get("n_self_layers", shape["n_layers"]))
        )
        self.cross_layers = nn.ModuleList(
            MirrorCrossLayer(shape, dtype) for _ in range(shape.get("n_cross_layers", 0))
        )
        self.final_norm = nn.Parameter(torch.empty(d, dtype=dtype))
        self.lm_head = nn.Linear(d, v, bias=False, dtype=dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        c_cache: torch.Tensor,
    ) -> torch.Tensor:
        h = self.embed(tokens)  # (B, L, d)
        budget = self.budget if self.budget > 0 else c_cache.shape[1]
        c = c_cache[:, : min(budget, c_cache.shape[1]), :]
        for lyr in self.self_layers:
            h = lyr(h, c)
        for lyr in self.cross_layers:
            h = lyr(h, c)
        h = _rmsnorm(h[:, -1], self.final_norm)
        return self.lm_head(h)  # (B, vocab)


def build_mirror(shape: dict, cached: int, *, dtype: str = "bf16") -> tuple[DeepinferMirror, tuple]:
    """The mirror plus a meta example input: `(tokens (1, L), c (1, cached, d_head))`.

    `cached` is the KV-cache length the trace's decode steps attend; a
    one-token `L = 1` mirrors one decode step, `L > 1` a prefill chunk.
    """
    dt: torch.dtype = getattr(torch, dtype, torch.bfloat16)
    with torch.device("meta"):
        model = DeepinferMirror(shape, dt)
        tokens = torch.zeros((1, 1), dtype=torch.long)
        c_cache = torch.zeros((1, max(1, cached), shape["d_head"]), dtype=dt)
    return model, (tokens, c_cache)
