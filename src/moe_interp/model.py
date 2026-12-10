"""MoE transformer with Switch aux-loss and DeepSeek-style aux-free routing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MoEConfig


# ------------------------------------------------------------------ norms ---
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# -------------------------------------------------------------------- RoPE --
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cos/sin tables (GPT-NeoX half-rotation convention)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int):
        cos = self.cos[:, :, :seq_len]
        sin = self.sin[:, :, :seq_len]
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


# --------------------------------------------------------------- attention ---
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MoEConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, Dh]
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope(q, k, T)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.proj(out)


# ------------------------------------------------------------------ experts --
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ------------------------------------------------------------------- router --
@dataclass
class RoutingStats:
    """Per-forward routing telemetry for one MoE layer."""

    probs: torch.Tensor          # [N, E] full softmax probabilities
    indices: torch.Tensor        # [N, k] selected expert ids (top-k)
    weights: torch.Tensor        # [N, k] renormalized weights (0 if dropped)
    load: torch.Tensor           # [E] kept-assignment counts per expert
    entropy: float               # mean per-token routing entropy (nats)
    dropped_fraction: float      # fraction of assignments dropped by capacity
    aux_loss: torch.Tensor       # scalar Switch aux loss (0 outside aux_loss mode)
    capacity: int                # per-expert capacity used this forward


class TopKRouter(nn.Module):
    """Top-k router supporting Switch aux loss and aux-loss-free bias updates.

    - aux_loss:  standard softmax gate; Switch load-balancing loss returned via
                 RoutingStats.aux_loss; capacity-factor token dropping applied.
    - aux_free:  scores = gate(x) + bias where bias is a non-gradient buffer
                 updated by the DeepSeek-style sign heuristic in update_bias().
    - disabled_experts: expert ids whose scores are masked to -inf *before*
                 top-k, so routing cleanly renormalizes over the survivors.
    """

    def __init__(self, cfg: MoEConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.mode = cfg.routing_mode
        self.capacity_factor = cfg.capacity_factor
        self.aux_coeff = cfg.aux_loss_coeff
        self.bias_lr = cfg.bias_lr
        self.weight = nn.Parameter(torch.empty(cfg.d_model, cfg.n_experts))
        nn.init.normal_(self.weight, std=0.02)
        # DeepSeek-style per-expert bias: a buffer, NOT a gradient parameter.
        self.register_buffer("bias", torch.zeros(cfg.n_experts))
        self.disabled_experts: Set[int] = set()
        self.top_k_override: Optional[int] = None
        self._pending_load: Optional[torch.Tensor] = None

    def effective_top_k(self) -> int:
        remaining = self.n_experts - len(self.disabled_experts)
        desired = self.top_k_override if self.top_k_override is not None else self.top_k
        return max(1, min(desired, remaining))

    def _capacity_mask(self, idx: torch.Tensor, k: int, cap: int, n: int) -> torch.Tensor:
        """Boolean [N,k] keep-mask: first `cap` assignments per expert survive."""
        e = self.n_experts
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        sorted_expert = flat[order]
        counts = torch.bincount(flat, minlength=e)
        starts = torch.cumsum(counts, 0) - counts
        ranks = torch.arange(flat.numel(), device=idx.device) - starts[sorted_expert]
        keep_sorted = ranks < cap
        keep_flat = torch.zeros_like(keep_sorted)
        keep_flat[order] = keep_sorted
        return keep_flat.reshape(n, k)

    def _aux_loss(self, probs: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Switch load-balancing loss: alpha * E * sum_e f_e * P_e."""
        n, k = idx.shape
        e = self.n_experts
        counts = torch.zeros(e, device=probs.device)
        counts.index_add_(0, idx.reshape(-1), torch.ones(n * k, device=probs.device))
        f = counts / (n * k)          # fraction of assignments per expert
        p = probs.mean(0)             # mean gate probability per expert
        return self.aux_coeff * e * (f * p).sum()

    def forward(self, x: torch.Tensor, training: bool = False) -> RoutingStats:
        n = x.shape[0]
        e = self.n_experts
        scores = x @ self.weight  # weight is [d_model, n_experts] -> [N, E]
        if self.mode == "aux_free":
            scores = scores + self.bias
        if self.disabled_experts:
            mask = torch.zeros(e, dtype=torch.bool, device=x.device)
            mask[list(self.disabled_experts)] = True
            scores = scores.masked_fill(mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        probs_stats = probs.detach()

        k = self.effective_top_k()
        vals, idx = probs.topk(k, dim=-1)
        w = vals / vals.sum(-1, keepdim=True).clamp_min(1e-9)

        cap = max(1, math.ceil(self.capacity_factor * n * k / e))
        keep = self._capacity_mask(idx, k, cap, n)
        w = w * keep.to(w.dtype)

        flat_idx = idx.reshape(-1)
        flat_keep = keep.reshape(-1)
        kept = int(flat_keep.sum())
        load = torch.zeros(e, device=x.device)
        if kept > 0:
            load.index_add_(
                0,
                flat_idx[flat_keep],
                torch.ones(kept, device=x.device),
            )
        dropped = 1.0 - kept / flat_idx.numel()
        entropy = float(
            -(probs_stats * probs_stats.clamp_min(1e-9).log()).sum(-1).mean()
        )
        aux = (
            self._aux_loss(probs, idx)
            if self.mode == "aux_loss"
            else x.new_zeros(())
        )
        if training and self.mode == "aux_free":
            self._pending_load = load.detach()
        return RoutingStats(probs, idx, w, load, entropy, dropped, aux, cap)

    def update_bias(self) -> None:
        """DeepSeek-V3 style bias update from the most recent training batch.

        Overloaded experts (load > mean) get their bias *decreased* so future
        routing sends them fewer tokens; underloaded experts get increased.
        """
        if self._pending_load is None:
            return
        load = self._pending_load
        mean = load.mean()
        self.bias.add_(self.bias_lr * torch.sign(mean - load))
        self._pending_load = None


# ------------------------------------------------------------------ blocks --
class MoEBlock(nn.Module):
    def __init__(self, cfg: MoEConfig) -> None:
        super().__init__()
        self.config = cfg
        self.norm = RMSNorm(cfg.d_model)
        self.vectorized = True  # False selects the sparse per-expert execution path
        if cfg.routing_mode == "dense":
            self.router: Optional[TopKRouter] = None
            self.experts = nn.ModuleList()
            self.shared = nn.ModuleList()
            self.ffn = SwiGLUExpert(cfg.d_model, cfg.dense_ffn_width)
        else:
            self.ffn = None
            self.router = TopKRouter(cfg)
            self.experts = nn.ModuleList(
                [SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_experts)]
            )
            self.shared = nn.ModuleList(
                [SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_shared_experts)]
            )

    def forward(self, x: torch.Tensor, training: bool = False):
        h = self.norm(x)
        if self.ffn is not None:
            return x + self.ffn(h), None
        B, T, D = h.shape
        hf = h.reshape(B * T, D)
        stats = self.router(hf, training=training)
        out = hf.new_zeros(hf.shape)
        for se in self.shared:
            out = out + se(hf)
        idx, w = stats.indices, stats.weights

        if not self.vectorized:
            # Sparse execution path: each expert computes only assignments
            # that survived capacity. Cost scales with kept assignments, matching
            # real sparse-MoE inference kernels; used for honest throughput
            # measurement. Mathematically identical to the vectorized path.
            for e, expert in enumerate(self.experts):
                if self.router is not None and e in self.router.disabled_experts:
                    continue
                assigned = (idx == e) & (w > 0)
                sel = assigned.any(1)
                if not bool(sel.any()):
                    continue
                rows = sel.nonzero(as_tuple=True)[0]
                slot_w = (w[rows] * assigned[rows].to(w.dtype)).sum(1, keepdim=True)
                contrib = expert(hf[rows]) * slot_w
                out = out.index_add(0, rows, contrib)
            return x + out.reshape(B, T, D), stats

        # Vectorized path: all active experts evaluated with one batched matmul
        # set, then selected outputs combined by the routing weights. Few large
        # kernels instead of many tiny ones — much faster for training on
        # GPU-class devices. Disabled experts are excluded from the batch, so
        # pruning genuinely reduces compute. Dropped tokens carry weight 0.
        active = [e for e in range(len(self.experts)) if e not in self.router.disabled_experts]
        n, d = hf.shape
        e_n = len(active)
        gate_w = torch.stack([self.experts[e].gate.weight for e in active])  # [E, dff, d]
        up_w = torch.stack([self.experts[e].up.weight for e in active])
        down_w = torch.stack([self.experts[e].down.weight for e in active])  # [E, d, dff]
        hb = hf.unsqueeze(0).expand(e_n, n, d)
        act = F.silu(torch.bmm(hb, gate_w.transpose(1, 2))) * torch.bmm(hb, up_w.transpose(1, 2))
        o = torch.bmm(act, down_w.transpose(1, 2))  # [E_active, N, d]

        wmat = hf.new_zeros(n, e_n)
        inv = torch.arange(len(self.experts), device=hf.device)
        if e_n != len(self.experts):
            remap = torch.zeros(len(self.experts), dtype=torch.long, device=hf.device)
            for pos, e in enumerate(active):
                remap[e] = pos
            inv = remap
        slot_active = inv[idx.reshape(-1)].reshape(idx.shape)
        wmat.scatter_(1, slot_active, w)
        contrib = torch.einsum("ne,end->nd", wmat, o)
        out = out + contrib
        return x + out.reshape(B, T, D), stats


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.moe = MoEBlock(cfg)

    def forward(self, x: torch.Tensor, training: bool = False):
        x = x + self.attn(self.attn_norm(x))
        x, stats = self.moe(x, training=training)
        return x, stats


# ------------------------------------------------------------------- model --
@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    aux_loss: Optional[torch.Tensor]
    stats: List[Optional[RoutingStats]]


class MoETransformer(nn.Module):
    """Decoder-only transformer; routing_mode in {aux_free, aux_loss, dense}."""

    def __init__(self, cfg: MoEConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings
        self.disabled_experts: Set[int] = set()
        self.layer_disabled: dict[int, Set[int]] = {}
        self.top_k_override: Optional[int] = None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def _sync_routing(self) -> None:
        for li, blk in enumerate(self.layers):
            router = blk.moe.router
            if router is not None:
                extra = self.layer_disabled.get(li, set())
                router.disabled_experts = set(self.disabled_experts) | set(extra)
                router.top_k_override = self.top_k_override

    def set_sparse_execution(self, sparse: bool) -> None:
        """Switch every MoE block between vectorized and sparse expert execution."""
        for blk in self.layers:
            if blk.moe.router is not None:
                blk.moe.vectorized = not sparse

    def update_expert_bias(self) -> None:
        for blk in self.layers:
            if blk.moe.router is not None:
                blk.moe.router.update_bias()

    def moe_routers(self) -> List[TopKRouter]:
        return [blk.moe.router for blk in self.layers if blk.moe.router is not None]

    def forward(
        self,
        input_ids: torch.Tensor,
        answer_mask: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        self._sync_routing()
        x = self.embed(input_ids)
        stats: List[Optional[RoutingStats]] = []
        for blk in self.layers:
            x, s = blk(x, training=self.training)
            stats.append(s)
        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if answer_mask is not None:
            shift_logits = logits[:, :-1, :]
            shift_labels = input_ids[:, 1:]
            shift_mask = answer_mask[:, 1:].bool()
            ce = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).view_as(shift_mask)
            loss = (ce * shift_mask).sum() / shift_mask.sum().clamp_min(1)

        aux_terms = [s.aux_loss for s in stats if s is not None]
        aux_loss = sum(aux_terms) if aux_terms else None
        return ModelOutput(logits=logits, loss=loss, aux_loss=aux_loss, stats=stats)
