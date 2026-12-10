"""Throughput and efficiency-frontier measurement.

Throughput: median of N timed eval-mode forward passes (after warmup) over a
fixed random batch, reported in tokens/second. Variants span the dense
FLOP-matched baseline, separately trained top-1/top-2 MoE models, an
inference-time top-4 override on the top-2 model, and pruned variants that
disable the least-used experts (by aggregate routing share).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch

from ..model import MoETransformer
from ..train import accuracy


@torch.no_grad()
def measure_throughput(
    model: MoETransformer,
    device: torch.device,
    batch_size: int = 64,
    seq_len: int = 32,
    warmup: int = 5,
    iters: int = 25,
    seed: int = 1234,
) -> float:
    """Median tokens/second of eval-mode forward passes on a fixed random batch."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(
        1,
        model.config.vocab_size,
        (batch_size, seq_len),
        generator=generator,
    ).to(device)
    for _ in range(warmup):
        model(ids)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(ids)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    median = times[len(times) // 2]
    return (batch_size * seq_len) / median


def benchmark_throughput(
    variants: Dict[str, dict],
    device: torch.device,
    test_loader,
    batch_size: int = 64,
    seq_len: int = 32,
    iters: int = 25,
) -> List[dict]:
    """Measure throughput + test accuracy for every variant.

    `variants` maps label -> {"model": MoETransformer, "top_k": int|None,
    "disabled": set[int]}. Mutates routing knobs on the provided models but
    restores them afterwards.
    """
    rows: List[dict] = []
    moe_models = []
    try:
        for label, spec in variants.items():
            model: MoETransformer = spec["model"]
            model.top_k_override = spec.get("top_k")
            model.disabled_experts = set(spec.get("disabled", set()))
            # Sparse execution so throughput scales with active compute,
            # matching real sparse-MoE inference kernels.
            model.set_sparse_execution(True)
            moe_models.append(model)
            thr = measure_throughput(model, device, batch_size, seq_len, iters=iters)
            acc = accuracy(model, test_loader, device)
            is_moe = bool(model.moe_routers())
            rows.append({
                "label": label,
                "throughput_tok_s": thr,
                "test_acc": acc,
                "top_k": (model.top_k_override or model.config.top_k) if is_moe else None,
                "active_experts": (
                    model.config.n_experts - len(model.disabled_experts) if is_moe else None
                ),
            })
    finally:
        seen = set()
        for model in moe_models:
            if id(model) in seen:
                continue
            seen.add(id(model))
            model.top_k_override = None
            model.disabled_experts = set()
            model.set_sparse_execution(False)
    return rows


def least_used_experts(routing: torch.Tensor, n: int) -> List[int]:
    """Indices of the n least-used experts by aggregate final-layer share."""
    share = routing[-1].sum(0)  # [E]
    order = share.argsort()
    return [int(i) for i in order[:n]]
