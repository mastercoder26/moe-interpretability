"""Expert×domain routing analysis.

Routing frequencies are extracted by running each domain's test split through
the model in eval mode and counting, per layer, how many top-k assignments
each expert receives from each domain. The resulting [n_layers, n_domains,
n_experts] tensor supports mutual information and load-imbalance metrics.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from ..datasets import (
    BRACKET_CLOSE,
    BRACKET_OPEN,
    DIGIT_0,
    DOMAIN_NAMES,
    LETTER_0,
    OP_ADD,
    OP_DIV,
)
from ..model import MoETransformer


@torch.no_grad()
def extract_routing_matrix(
    model: MoETransformer,
    domain_loaders: Dict[str, DataLoader],
    device: torch.device,
) -> torch.Tensor:
    """Count top-k routing assignments per layer/domain/expert.

    Returns float tensor [n_layers, n_domains, n_experts] of *shares* —
    each [layer, domain, :] slice sums to 1.
    """
    model.eval()
    n_layers = len(model.moe_routers())
    if n_layers == 0:
        raise ValueError("model has no MoE routers (dense mode?)")
    n_experts = model.config.n_experts
    counts = torch.zeros(n_layers, len(DOMAIN_NAMES), n_experts, dtype=torch.float64)
    for di, domain in enumerate(DOMAIN_NAMES):
        loader = domain_loaders[domain]
        for ids, mask in loader:
            ids = ids.to(device)
            out = model(ids)
            layer = 0
            for stats in out.stats:
                if stats is None:
                    continue
                # exclude padding rows: count assignments from real tokens only
                real = (ids != 0).reshape(-1)
                idx = stats.indices.reshape(-1, stats.indices.shape[-1])[real.cpu()]
                flat = idx.reshape(-1).cpu()
                counts[layer, di].index_add_(
                    0, flat, torch.ones(flat.numel(), dtype=torch.float64)
                )
                layer += 1
    totals = counts.sum(-1, keepdim=True).clamp_min(1e-9)
    return counts / totals


def compute_mutual_information(routing: torch.Tensor) -> List[float]:
    """I(Domain ; Expert) in bits, per layer, from normalized routing shares."""
    n_layers, n_domains, n_experts = routing.shape
    mi: List[float] = []
    for layer in range(n_layers):
        joint = routing[layer] / routing[layer].sum()  # p(d, e)
        pd = joint.sum(1, keepdim=True)  # [D,1]
        pe = joint.sum(0, keepdim=True)  # [1,E]
        indep = pd @ pe
        ratio = (joint / indep.clamp_min(1e-12)).clamp_min(1e-12)
        contrib = joint * ratio.log2()
        mi.append(float(contrib.sum()))
    return mi


def compute_load_imbalance(routing: torch.Tensor) -> List[float]:
    """max/mean expert load ratio per layer (1.0 = perfectly balanced)."""
    n_layers = routing.shape[0]
    out: List[float] = []
    for layer in range(n_layers):
        load = routing[layer].sum(0)  # total share per expert across domains
        out.append(float(load.max() / load.mean().clamp_min(1e-12)))
    return out


# token-type buckets over the task vocabulary
def _token_type(tok: int) -> int:
    if DIGIT_0 <= tok < DIGIT_0 + 10:
        return 0  # digits
    if OP_ADD <= tok <= OP_DIV:
        return 1  # arithmetic operators
    if tok in BRACKET_OPEN or tok in BRACKET_CLOSE:
        return 2  # brackets
    if LETTER_0 <= tok < LETTER_0 + 8:
        return 3  # letters
    return 4  # other (control, domain tags, T/F, boolean ops)


TOKEN_TYPE_NAMES = ["digits", "arith_ops", "brackets", "letters", "other"]


@torch.no_grad()
def compute_token_type_routing(
    model: MoETransformer,
    domain_loaders: Dict[str, DataLoader],
    device: torch.device,
) -> torch.Tensor:
    """Routing share by surface token type in the final MoE layer.

    Returns [n_token_types, n_experts] — each row sums to 1. Measures whether
    experts organize along token-type lines independent of domain identity.
    """
    model.eval()
    n_experts = model.config.n_experts
    counts = torch.zeros(len(TOKEN_TYPE_NAMES), n_experts, dtype=torch.float64)
    for domain in DOMAIN_NAMES:
        for ids, mask in domain_loaders[domain]:
            ids_dev = ids.to(device)
            out = model(ids_dev)
            stats = [s for s in out.stats if s is not None]
            if not stats:
                continue
            final = stats[-1]
            idx = final.indices.cpu()  # [B*T, k]
            flat_ids = ids.reshape(-1)
            real = flat_ids != 0
            sel_rows = idx[real]
            types = torch.tensor([_token_type(t) for t in flat_ids[real].tolist()])
            # replicate type per top-k slot
            types = types.unsqueeze(1).expand_as(sel_rows).reshape(-1)
            experts = sel_rows.reshape(-1)
            for tt in range(len(TOKEN_TYPE_NAMES)):
                rows = experts[types == tt]
                if rows.numel():
                    counts[tt].index_add_(
                        0, rows, torch.ones(rows.numel(), dtype=torch.float64)
                    )
    totals = counts.sum(-1, keepdim=True).clamp_min(1e-9)
    return counts / totals
