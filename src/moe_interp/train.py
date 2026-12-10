"""Training loop for the MoE interpretability suite.

AdamW + linear-warmup/cosine schedule + gradient clipping. In aux-free mode the
DeepSeek-style bias update hook fires after every optimizer step. The trainer
logs the validation curve against both optimizer step and cumulative active
FLOPs, counted analytically (attention + active expert FFN FLOPs per token,
backward = 2x forward).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from .config import MoEConfig
from .datasets import MultiDomainDataset
from .model import MoETransformer


def select_device(override: Optional[str] = None) -> torch.device:
    """Pick cuda -> mps -> cpu, honoring an explicit override."""
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def active_flops_per_token(cfg: MoEConfig, seq_len: int) -> float:
    """Analytic forward FLOPs per token for one forward pass.

    Attention: qkv (2*3d^2) + out proj (2*d^2) + causal attention matmuls
    (~2 * 2 * (T/2) * d per token).  FFN: SwiGLU expert = 3 matmuls = 6*d*d_ff
    per active expert slot; dense uses the FLOP-matched width.
    """
    d = cfg.d_model
    attn = 8.0 * d * d + 4.0 * (seq_len / 2.0) * d
    if cfg.routing_mode == "dense":
        ffn = 6.0 * d * cfg.dense_ffn_width
    else:
        active_slots = cfg.top_k + cfg.n_shared_experts
        ffn = 6.0 * d * cfg.d_ff * active_slots
    return cfg.n_layers * (attn + ffn)


@dataclass
class CurvePoint:
    step: int
    epoch: int
    flops: float          # cumulative training FLOPs (fwd + 2x bwd)
    train_loss: float
    val_loss: float
    val_acc: float


@dataclass
class TrainResult:
    mode: str
    model: MoETransformer
    curve: List[CurvePoint] = field(default_factory=list)
    test_acc: float = 0.0
    test_per_domain: Dict[str, float] = field(default_factory=dict)
    val_acc_final: float = 0.0
    wall_time_s: float = 0.0
    device: str = "cpu"
    epochs: int = 0
    steps: int = 0
    total_flops: float = 0.0
    seed: int = 0


@torch.no_grad()
def evaluate(model: MoETransformer, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Mean answer-token loss and accuracy over a loader."""
    model.eval()
    total_loss = 0.0
    total_tok = 0
    correct = 0
    for ids, mask in loader:
        ids, mask = ids.to(device), mask.to(device)
        out = model(ids, mask)
        sl = out.logits[:, :-1]
        sy = ids[:, 1:]
        sm = mask[:, 1:].bool()
        n = int(sm.sum())
        total_loss += float(out.loss) * n
        correct += int(((sl.argmax(-1) == sy) & sm).sum())
        total_tok += n
    return total_loss / max(total_tok, 1), correct / max(total_tok, 1)


@torch.no_grad()
def accuracy(model: MoETransformer, loader: DataLoader, device: torch.device) -> float:
    return evaluate(model, loader, device)[1]


def train_model(
    cfg: MoEConfig,
    dataset: MultiDomainDataset,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 9e-4,
    weight_decay: float = 0.01,
    seed: int = 0,
    warmup_frac: float = 0.05,
    log_prefix: str = "",
) -> TrainResult:
    """Train one model variant and evaluate it on the test split."""
    torch.manual_seed(seed)
    model = MoETransformer(cfg).to(device)
    train_loader = dataset.loader("train", batch_size=batch_size)
    val_loader = dataset.loader("val", batch_size=512, shuffle=False)
    test_loader = dataset.loader("test", batch_size=512, shuffle=False)
    test_by_domain = dataset.domain_loaders("test", batch_size=512)

    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(warmup_frac * total_steps))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        progress = (s - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    flop_per_tok = active_flops_per_token(cfg, dataset.max_seq_len // 2)
    result = TrainResult(mode=cfg.routing_mode, model=model, device=str(device), seed=seed)
    step = 0
    cum_flops = 0.0
    t0 = time.time()
    print(f"{log_prefix}[{cfg.routing_mode}] training on {device} "
          f"({epochs} epochs x {steps_per_epoch} steps)", flush=True)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        ep_batches = 0
        for ids, mask in train_loader:
            ids, mask = ids.to(device), mask.to(device)
            out = model(ids, mask)
            loss = out.loss + (out.aux_loss if out.aux_loss is not None else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if cfg.routing_mode == "aux_free":
                model.update_expert_bias()
            step += 1
            n_tok = int((ids != 0).sum())
            # forward + backward (2x forward) for non-pad tokens
            cum_flops += 3.0 * flop_per_tok * n_tok
            ep_loss += float(loss.detach())
            ep_batches += 1
        val_loss, val_acc = evaluate(model, val_loader, device)
        result.curve.append(
            CurvePoint(
                step=step,
                epoch=epoch + 1,
                flops=cum_flops,
                train_loss=ep_loss / max(ep_batches, 1),
                val_loss=val_loss,
                val_acc=val_acc,
            )
        )
        print(f"{log_prefix}[{cfg.routing_mode}] ep{epoch + 1}/{epochs} "
              f"train_loss={ep_loss / max(ep_batches, 1):.3f} val_loss={val_loss:.3f} "
              f"val_acc={val_acc:.3f} t={time.time() - t0:.0f}s", flush=True)

    result.val_acc_final = result.curve[-1].val_acc
    _, result.test_acc = evaluate(model, test_loader, device)
    result.test_per_domain = {
        d: accuracy(model, loader, device) for d, loader in test_by_domain.items()
    }
    result.wall_time_s = time.time() - t0
    result.epochs = epochs
    result.steps = step
    result.total_flops = cum_flops
    print(f"{log_prefix}[{cfg.routing_mode}] done: test_acc={result.test_acc:.3f} "
          f"per-domain={ {k: round(v, 3) for k, v in result.test_per_domain.items()} } "
          f"in {result.wall_time_s:.0f}s", flush=True)
    return result
