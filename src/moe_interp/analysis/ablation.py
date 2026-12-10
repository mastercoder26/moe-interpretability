"""Causal expert ablation.

Disabling an expert masks its router logit to -inf in every MoE layer (the
model-level `disabled_experts` set), forcing tokens to reroute to surviving
experts. We measure the per-domain answer-token accuracy drop relative to the
intact model. Each domain's *specialist* is the expert with the largest
routing share in the final MoE layer; the headline comparison is the drop from
disabling the specialist vs the mean drop from disabling each non-specialist.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from ..datasets import DOMAIN_NAMES
from ..model import MoETransformer
from ..train import accuracy


def specialist_experts(routing: torch.Tensor) -> Dict[str, int]:
    """Per-domain specialist = argmax expert share in the final layer."""
    final = routing[-1]  # [n_domains, n_experts]
    return {
        domain: int(final[di].argmax()) for di, domain in enumerate(DOMAIN_NAMES)
    }


def _set_ablation(model: MoETransformer, expert: int | None, scope: str, target_layer: int) -> None:
    """Enable/disable one expert either across all layers or in one layer."""
    model.disabled_experts = set()
    model.layer_disabled = {}
    if expert is None:
        return
    if scope == "all":
        model.disabled_experts = {expert}
    else:
        model.layer_disabled = {target_layer: {expert}}


def run_expert_ablation(
    model: MoETransformer,
    domain_loaders: Dict[str, DataLoader],
    device: torch.device,
    routing: torch.Tensor,
    scope: str = "final_layer",
) -> dict:
    """Disable each expert in turn; measure per-domain accuracy drop (points).

    scope="final_layer": disable only in the final MoE layer — the same layer
    whose routing shares define each domain's specialist, making the causal
    test layer-aligned. scope="all": disable across every MoE layer.

    Returns baseline accuracies, the per-expert drop matrix and the
    specialist/non-specialist comparison used in dashboard panel (b).
    """
    target_layer = routing.shape[0] - 1
    _set_ablation(model, None, scope, target_layer)
    base = {d: accuracy(model, loader, device) for d, loader in domain_loaders.items()}
    n_experts = model.config.n_experts
    drops = torch.zeros(n_experts, len(DOMAIN_NAMES))
    for e in range(n_experts):
        _set_ablation(model, e, scope, target_layer)
        for di, domain in enumerate(DOMAIN_NAMES):
            acc = accuracy(model, domain_loaders[domain], device)
            drops[e, di] = (base[domain] - acc) * 100.0  # accuracy points
    _set_ablation(model, None, scope, target_layer)

    spec = specialist_experts(routing)
    per_domain: Dict[str, dict] = {}
    for di, domain in enumerate(DOMAIN_NAMES):
        sp = spec[domain]
        non_spec = [e for e in range(n_experts) if e != sp]
        per_domain[domain] = {
            "specialist": sp,
            "specialist_drop": float(drops[sp, di]),
            "non_specialist_drop_mean": float(drops[non_spec, di].mean()),
        }
    return {
        "baseline_acc": base,
        "scope": scope,
        "drops_matrix": drops.tolist(),  # [expert][domain] accuracy-point drops
        "specialists": spec,
        "per_domain": per_domain,
    }
