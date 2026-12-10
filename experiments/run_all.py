"""End-to-end experiment runner for the MoE interpretability suite.

Trains dense / aux-loss / aux-free (+ aux-free top-1) models on the 4-domain
suite with identical data, steps and seeds, then runs routing, ablation and
efficiency analyses, writing results/metrics.json + results/chart_data.json
and rendering results/dashboard.png via scripts/render_dashboard.py.

Usage:
    python experiments/run_all.py [--quick] [--device cpu|mps|cuda] [--epochs N]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moe_interp.analysis.ablation import run_expert_ablation  # noqa: E402
from moe_interp.analysis.efficiency import (  # noqa: E402
    benchmark_throughput,
    least_used_experts,
)
from moe_interp.analysis.routing import (  # noqa: E402
    compute_load_imbalance,
    compute_mutual_information,
    compute_token_type_routing,
    extract_routing_matrix,
)
from moe_interp.config import MoEConfig  # noqa: E402
from moe_interp.datasets import DOMAIN_NAMES, MultiDomainDataset  # noqa: E402
from moe_interp.train import select_device, train_model  # noqa: E402

SEED = 1234
RESULTS = ROOT / "results"


def sig4(x: float) -> float:
    import math
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + 3)


def downsample(xs, ys, cap=60):
    if len(xs) <= cap:
        return list(xs), list(ys)
    stride = max(1, len(xs) // cap)
    xs = list(xs)[::stride]
    ys = list(ys)[::stride]
    return xs, ys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fast smoke mode (<=3 min)")
    parser.add_argument("--device", default=None, help="cpu | mps | cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", default=str(RESULTS))
    args = parser.parse_args()
    out_dir = Path(args.out)

    torch.set_num_threads(4)  # shared machine: stay within the CPU budget
    device = select_device(args.device)
    epochs = args.epochs or (3 if args.quick else 36)
    lr = 9e-4
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device} quick={args.quick} epochs={epochs}", flush=True)
    dataset = MultiDomainDataset(seed=SEED)

    # ------------------------------------------------------------- training
    trained = {}
    mode_specs = [
        ("aux_free", {}),
        ("aux_loss", {}),
        ("dense", {}),
        ("aux_free_top1", {"routing_mode": "aux_free", "top_k": 1}),
    ]
    for name, overrides in mode_specs:
        cfg_kwargs = dict(overrides)
        if "routing_mode" not in cfg_kwargs:
            cfg_kwargs["routing_mode"] = name
        cfg = MoEConfig(seed=SEED, **cfg_kwargs)
        trained[name] = train_model(
            cfg, dataset, device, epochs=epochs, lr=lr, seed=SEED, log_prefix="  ",
        )

    aux_free = trained["aux_free"].model
    for name, res in trained.items():
        torch.save(res.model.state_dict(), out_dir / f"ckpt_{name}.pt")
    test_loader = dataset.loader("test", batch_size=512, shuffle=False)
    test_by_domain = dataset.domain_loaders("test", batch_size=512)

    # Ablation accuracy is a causal measurement, not a generalization estimate:
    # use every split (train+val+test) per domain for statistical power —
    # arithmetic's disjoint test split alone is only ~30 answer positions.
    from torch.utils.data import DataLoader, TensorDataset
    eval_by_domain = {}
    for d in DOMAIN_NAMES:
        ids = torch.cat([dataset._tensors(d, s)[0] for s in ("train", "val", "test")])
        mask = torch.cat([dataset._tensors(d, s)[1] for s in ("train", "val", "test")])
        eval_by_domain[d] = DataLoader(TensorDataset(ids, mask), batch_size=512, shuffle=False)

    # -------------------------------------------------------------- routing
    print("extracting routing matrices...", flush=True)
    routing_free = extract_routing_matrix(aux_free, test_by_domain, device)
    routing_loss = extract_routing_matrix(trained["aux_loss"].model, test_by_domain, device)
    mi_free = compute_mutual_information(routing_free)
    imb_free = compute_load_imbalance(routing_free)
    imb_loss = compute_load_imbalance(routing_loss)
    token_type = compute_token_type_routing(aux_free, test_by_domain, device)

    # ------------------------------------------------------------- ablation
    print("running causal expert ablation...", flush=True)
    ablation = run_expert_ablation(aux_free, eval_by_domain, device, routing_free, scope="all")
    ablation_final = run_expert_ablation(aux_free, eval_by_domain, device, routing_free, scope="final_layer")

    # ----------------------------------------------------------- efficiency
    print("benchmarking throughput frontier...", flush=True)
    iters = 10 if args.quick else 30
    drop2 = set(least_used_experts(routing_free, 2))
    drop4 = set(least_used_experts(routing_free, 4))
    variants = {
        "dense (FLOP-matched)": {"model": trained["dense"].model},
        "MoE top-1 (trained)": {"model": trained["aux_free_top1"].model},
        "MoE top-2": {"model": aux_free},
        "MoE top-4 (override)": {"model": aux_free, "top_k": 4},
        "MoE top-2, pruned-2": {"model": aux_free, "disabled": drop2},
        "MoE top-2, pruned-4": {"model": aux_free, "disabled": drop4},
    }
    # Throughput measured on CPU with sparse expert execution: cost scales with
    # active assignments, matching real sparse-MoE inference kernels (MPS training
    # uses the vectorized all-expert path, whose cost is k-invariant and thus
    # meaningless for an efficiency frontier).
    cpu_device = torch.device("cpu")
    seen_models = set()
    for spec in variants.values():
        if id(spec["model"]) not in seen_models:
            spec["model"].to(cpu_device)
            seen_models.add(id(spec["model"]))
    frontier = benchmark_throughput(variants, cpu_device, test_loader, iters=iters)

    # --------------------------------------------------------- metrics.json
    wall = time.time() - t_start
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "hardware": platform.platform() + " / " + platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seed": SEED,
        "quick": args.quick,
        "epochs": epochs,
        "lr": lr,
        "wall_time_s": round(wall, 1),
        "split_sizes": dataset.split_sizes(),
        "training": {
            name: {
                "test_acc": res.test_acc,
                "test_per_domain": res.test_per_domain,
                "val_acc_final": res.val_acc_final,
                "wall_time_s": round(res.wall_time_s, 1),
                "steps": res.steps,
                "total_tflops": res.total_flops / 1e12,
                "curve": [
                    {
                        "step": c.step,
                        "tflops": c.flops / 1e12,
                        "train_loss": c.train_loss,
                        "val_loss": c.val_loss,
                        "val_acc": c.val_acc,
                    }
                    for c in res.curve
                ],
            }
            for name, res in trained.items()
        },
        "routing": {
            "matrix_aux_free": routing_free.tolist(),
            "matrix_aux_loss": routing_loss.tolist(),
            "mutual_information_bits": mi_free,
            "load_imbalance_aux_free": imb_free,
            "load_imbalance_aux_loss": imb_loss,
            "token_type_routing": token_type.tolist(),
        },
        "ablation": ablation,
        "ablation_final_layer": ablation_final,
        "efficiency": frontier,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {out_dir / 'metrics.json'}", flush=True)

    # ------------------------------------------------------ chart_data.json
    heat = routing_free[-1].tolist()  # [n_domains, n_experts] final layer
    curve_series = []
    style = {"aux_free": {}, "aux_loss": {"dashed": True}, "dense": {}}
    nice = {"aux_free": "MoE aux-free", "aux_loss": "MoE aux-loss", "dense": "Dense"}
    for name in ("aux_free", "aux_loss", "dense"):
        c = trained[name].curve
        xs = [pt.flops / 1e12 for pt in c]
        ys = [pt.val_loss for pt in c]
        xs, ys = downsample(xs, ys)
        curve_series.append({
            "name": nice[name],
            "x": [sig4(v) for v in xs],
            "y": [sig4(v) for v in ys],
            "annotate_extrema": True,
            **style[name],
        })

    # panel (e): choose the more informative real result — aux_free vs aux_loss
    # per-layer imbalance comparison, unless the two are nearly identical
    # (max gap < 0.1), in which case token-type structure is more informative.
    imb_gap = max(abs(a - b) for a, b in zip(imb_free, imb_loss))
    layers = [str(i) for i in range(len(imb_free))]
    if imb_gap >= 0.1:
        panel_e = {
            "kind": "bar",
            "title": "(e) Per-layer load imbalance by balancing mechanism",
            "x_label": "Layer",
            "y_label": "Load imbalance (max/mean)",
            "groups": layers,
            "series": [
                {"name": "aux-free bias", "values": [sig4(v) for v in imb_free]},
                {"name": "aux loss", "values": [sig4(v) for v in imb_loss]},
            ],
        }
        panel_e_choice = "imbalance_comparison"
    else:
        from moe_interp.analysis.routing import TOKEN_TYPE_NAMES
        tt = token_type.tolist()
        # entropy in bits of each expert's token-type distribution (final layer)
        import math
        entropies = []
        n_experts = len(tt[0])
        for e in range(n_experts):
            col = [tt[t][e] for t in range(len(TOKEN_TYPE_NAMES))]
            s = sum(col) or 1.0
            p = [c / s for c in col]
            entropies.append(-sum(pi * math.log2(pi) for pi in p if pi > 0))
        panel_e = {
            "kind": "bar",
            "title": "(e) Token-type routing entropy per expert (bits)",
            "x_label": "Expert",
            "y_label": "Entropy (bits)",
            "groups": [f"E{e}" for e in range(n_experts)],
            "series": [
                {"name": "type entropy", "values": [sig4(v) for v in entropies]},
            ],
        }
        panel_e_choice = "token_type_entropy"

    chart = {
        "project": "moe-interpretability",
        "title": "Mixture-of-Experts Interpretability — routing specialization, causal ablation, efficiency",
        "generated_at": metrics["generated_at"],
        "panels": [
            {
                "kind": "heatmap",
                "title": "(a) Expert–domain routing share, final MoE layer (aux-free)",
                "x_label": "Expert",
                "y_label": "Domain",
                "x_labels": [f"E{e}" for e in range(len(heat[0]))],
                "y_labels": list(DOMAIN_NAMES),
                "matrix": [[sig4(v) for v in row] for row in heat],
                "value_format": ".2f",
            },
            {
                "kind": "bar",
                "title": "(b) Causal ablation: accuracy drop when disabling experts",
                "x_label": "Domain",
                "y_label": "Accuracy drop (pp)",
                "groups": list(DOMAIN_NAMES),
                "series": [
                    {
                        "name": "specialist disabled",
                        "values": [sig4(ablation["per_domain"][d]["specialist_drop"]) for d in DOMAIN_NAMES],
                    },
                    {
                        "name": "non-specialist disabled (mean)",
                        "values": [sig4(ablation["per_domain"][d]["non_specialist_drop_mean"]) for d in DOMAIN_NAMES],
                    },
                ],
            },
            {
                "kind": "line",
                "title": "(c) Validation loss vs cumulative active training compute",
                "x_label": "Active training compute (TFLOPs)",
                "y_label": "Validation loss",
                "series": curve_series,
            },
            {
                "kind": "twin",
                "title": "(d) Load imbalance and domain–expert mutual information per layer",
                "x_label": "Layer",
                "y_label": "Load imbalance (max/mean)",
                "y2_label": "I(domain;expert) (bits)",
                "groups": layers,
                "bars": {"name": "imbalance", "values": [sig4(v) for v in imb_free]},
                "line": {"name": "mutual information", "values": [sig4(v) for v in mi_free]},
            },
            panel_e,
            {
                "kind": "scatter",
                "title": "(f) Efficiency frontier: throughput vs test accuracy",
                "x_label": "Throughput (tok/s)",
                "y_label": "Test accuracy (%)",
                "points": [
                    {
                        "x": sig4(row["throughput_tok_s"]),
                        "y": sig4(row["test_acc"] * 100.0),
                        "label": row["label"],
                        "size": 55,
                    }
                    for row in frontier
                ],
                "connect_in_x_order": False,
            },
        ],
    }
    metrics["panel_e_choice"] = panel_e_choice
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "chart_data.json").write_text(json.dumps(chart, indent=2))
    print(f"wrote {out_dir / 'chart_data.json'} (panel e: {panel_e_choice})", flush=True)

    # -------------------------------------------------------------- render
    render = ROOT / "scripts" / "render_dashboard.py"
    subprocess.run(
        [sys.executable, str(render),
         "--input", str(out_dir / "chart_data.json"),
         "--output", str(out_dir / "dashboard.png")],
        check=True,
    )
    print(f"done in {wall:.0f}s — dashboard at {out_dir / 'dashboard.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
