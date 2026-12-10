# Mixture-of-Experts Interpretability

A small, fully reproducible research suite for measuring **how experts specialize** in a decoder-only mixture-of-experts (MoE) transformer. The project trains matched dense and MoE models on four synthetic reasoning domains, then measures routing statistics, causal expert ablations, mutual information, load imbalance, and a throughput/accuracy efficiency frontier.

The committed artifacts in `results/` are real measurements from the full 36-epoch run (not fabricated or hand-edited):

![Six-panel experiment dashboard](results/dashboard.png)

## What is measured

The experiment compares four models trained with the same seed, dataset, batch size, and optimizer-step count:

1. **MoE aux-free** — top-2 routing with DeepSeek-style auxiliary-loss-free expert-bias updates.
2. **MoE aux-loss** — top-2 routing with a Switch-style load-balancing loss.
3. **Dense FLOP-matched** — no router; one wide SwiGLU FFN whose width matches the MoE's active expert compute.
4. **MoE top-1 aux-free** — a separately trained sparse model using one routed expert per token.

The synthetic suite has four disjoint domains:

| Domain | Task | train/val/test examples |
|---|---|---:|
| arithmetic | one-digit `+`, `-`, `*` result | 91/30/31 |
| logic | parenthesized Boolean expression evaluation | 471/157/158 |
| code_syntax | final bracket prediction in a balanced sequence | 540/180/180 |
| pattern_copy | next symbol in a period-2 alternating pattern | 72/24/24 |

All splits are disjoint exact sequences. Accuracy is answer-token accuracy under the answer mask. Every answer in this suite is exactly one token, so **token accuracy and exact-match answer accuracy are identical** here.

## Architecture

- Decoder-only transformer, 4 layers, hidden width 128, 4 attention heads, RoPE, RMSNorm, tied embeddings.
- MoE feed-forward block: 8 routed SwiGLU experts of width 256 plus 1 always-active shared expert.
- Default routing: top-2 with capacity factor 1.5.
- Dense baseline FFN width: `(top_k + shared) × 256 = 768`, matching active FFN FLOPs of the top-2 MoE.
- Maximum sequence length 48; vocabulary size 96.
- Optimizer: AdamW, linear warmup plus cosine decay, gradient clipping, learning rate `9e-4`, weight decay `0.01`, seed `1234`.
- Full run: 36 epochs, 324 optimizer steps per model.

## Results

### Test accuracy

The overall column is the token-weighted accuracy over the concatenated test split, not a macro-average over domains. Per-domain majority-class baselines on the test split are 22.6% (arithmetic), 51.9% (logic), 38.9% (code syntax), and 20.8% (pattern copy), so the models are well above simple majority prediction in every domain, although arithmetic remains the hardest compositional task.

| Model | Overall | Arithmetic | Logic | Code syntax | Pattern copy | Final val. acc. | Active train TFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| MoE aux-free top-2 | 90.33% | 45.16% | 85.44% | 98.89% | 100.00% | 90.54% | 9.672 |
| MoE aux-loss top-2 | 86.77% | 45.16% | 78.48% | 98.89% | 91.67% | 87.21% | 9.672 |
| Dense FLOP-matched | 92.11% | 48.39% | 91.77% | 98.89% | 100.00% | 91.82% | 9.672 |
| MoE aux-free top-1 | 87.79% | 45.16% | 82.28% | 99.44% | 87.50% | 87.21% | 7.057 |

The dense model is the strongest generalizer in this run. The aux-free top-2 MoE closes much of the gap to dense and performs better than the aux-loss MoE on overall test accuracy.

### Routing specialization and balance

Routing shares were measured on the test split. In the final MoE layer, the largest expert share for each domain was:

| Domain | Final-layer specialist | Specialist routing share |
|---|---|---:|
| arithmetic | E0 | 44.62% |
| logic | E1 | 38.87% |
| code_syntax | E5 | 22.81% |
| pattern_copy | E2 | 28.44% |

Domain–expert mutual information is positive in every layer and generally increases with depth, although it is not perfectly monotone (layer 2 dips slightly below layer 1):

| Layer | I(domain; expert), bits | Imbalance, aux-free | Imbalance, aux-loss |
|---:|---:|---:|---:|
| 0 | 0.1312 | 1.7336 | 1.6099 |
| 1 | 0.4415 | 1.4124 | 1.4460 |
| 2 | 0.4052 | 1.3946 | 1.5188 |
| 3 | 0.5831 | 1.2682 | 1.6497 |

Mean layer imbalance is lower for aux-free routing (**1.452**) than for aux-loss routing (**1.556**). The aux-free advantage appears in layers 1–3; layer 0 is a small exception. Panel (e) therefore uses the direct aux-free-vs-aux-loss imbalance comparison rather than token-type entropy: the maximum per-layer gap is 0.382, above the 0.1 informativeness threshold implemented in `experiments/run_all.py`.

### Causal expert ablation

For ablation, one expert at a time was masked in every MoE layer and tokens were allowed to reroute. The table reports accuracy drops in percentage points relative to the intact model. Because some test domains contain only a few dozen examples, the ablation measurement uses all disjoint train/val/test examples for statistical power. This is appropriate for a causal intervention measurement, but it is **not** a held-out generalization estimate and should not be compared directly with the test table above.

| Domain | Specialist disabled | Non-specialist mean | Specialist minus non-specialist |
|---|---:|---:|---:|
| arithmetic | 4.605 pp | 2.632 pp | +1.974 pp |
| logic | 2.926 pp | 2.999 pp | −0.073 pp |
| code_syntax | −0.111 pp | 0.079 pp | −0.190 pp |
| pattern_copy | 9.167 pp | 3.690 pp | +5.476 pp |

The causal result is deliberately nuanced rather than a forced one-expert/one-domain story:

- Arithmetic and pattern copy show clear specialist causality.
- Logic is effectively tied: the −0.073 pp difference is about half of one sequence in the evaluation pool. Logic also relies heavily on a second expert (E4), whose ablation causes a larger drop, so its computation is distributed rather than cleanly modular.
- Code syntax is diffuse across experts; the −0.111 pp value means accuracy changed by only about one to two sequences after ablation. It should be read as no measurable single-specialist effect, not as evidence that removing useful computation helps in general.
- Final-layer-only ablations are nearly zero for most domains, so the all-layer intervention is the informative causal measurement in this small model. Both variants are recorded in `results/metrics.json`.

### Efficiency frontier

Throughput is the median of 30 timed eval-mode forward passes after warmup, measured on CPU with the sparse expert-execution path so cost scales with kept active assignments (capacity-dropped assignments are not computed). The timing batch is a fixed 64×32 random-token batch. Accuracy is the concatenated test accuracy.

| Variant | Throughput (tok/s) | Test accuracy |
|---|---:|---:|
| Dense FLOP-matched | 202,533 | 92.11% |
| MoE top-1, separately trained | 113,123 | 87.79% |
| MoE top-2 | 95,595 | 90.33% |
| MoE top-4, inference-time override | 66,496 | 90.08% |
| MoE top-2, 2 least-used experts pruned | 106,992 | 89.57% |
| MoE top-2, 4 least-used experts pruned | 126,179 | 83.46% |

At this small scale the dense model dominates raw throughput because one wide FFN is much easier for CPU kernels to execute than many tiny expert matmuls. The sparse result is still useful: pruning two little-used experts improves throughput by about 12% relative to unpruned top-2 while losing only 0.76 accuracy points; aggressive four-expert pruning is faster still but costs 6.87 accuracy points. CPU throughput is noisy at this scale, so the ordering and accuracy trade-off are more important than the exact absolute numbers.

## Dashboard panels

`results/chart_data.json` contains exactly six contract-compliant panels:

- **(a)** final-layer expert×domain routing heatmap for the aux-free model;
- **(b)** causal specialist/non-specialist ablation drops;
- **(c)** validation loss versus cumulative active training TFLOPs;
- **(d)** per-layer load imbalance and domain–expert mutual information;
- **(e)** per-layer imbalance for aux-free versus aux-loss routing;
- **(f)** throughput/accuracy efficiency frontier.

## Reproduce

The project is pure Python/PyTorch. In the portfolio environment:

```bash
cd /Users/akhilkonduru/VSC/portfolio/projects1/moe-interpretability

# run tests (includes a fast end-to-end smoke run)
/tmp/projects1-venv/bin/python -m pytest -q

# full experiment; writes metrics.json, chart_data.json, dashboard.png
# device selection is cuda -> mps -> cpu unless --device is supplied
/tmp/projects1-venv/bin/python experiments/run_all.py --device mps

# quick smoke experiment (reduced epochs; for pipeline verification, not the committed numbers)
/tmp/projects1-venv/bin/python experiments/run_all.py --quick

# re-render the committed chart data without retraining
/tmp/projects1-venv/bin/python scripts/render_dashboard.py \
  --input results/chart_data.json \
  --output results/dashboard.png
```

For a fresh environment, install the package first:

```bash
python -m pip install -e '.[dev]'
python experiments/run_all.py --quick
```

The committed full run used Python 3.12.16, PyTorch 2.15.0, transformers 5.27.0, macOS arm64, MPS training device, seed 1234, and took 332.1 seconds of wall time including analysis. Model checkpoints (`results/ckpt_*.pt`) are kept on disk for local inspection but intentionally excluded from git because of their size.

## Repository layout

```text
experiments/run_all.py          # single end-to-end experiment entry point
scripts/render_dashboard.py     # shared contract renderer, verbatim copy
src/moe_interp/config.py        # model/training configuration and HF config export
src/moe_interp/datasets.py      # deterministic four-domain synthetic suite
src/moe_interp/model.py         # RoPE transformer, router, experts, dense baseline
src/moe_interp/train.py         # AdamW trainer, evaluation, analytic FLOP accounting
src/moe_interp/analysis/        # routing, ablation and efficiency measurements
tests/                          # unit tests plus quick end-to-end smoke test
results/metrics.json            # full raw measured results
results/chart_data.json         # normalized six-panel chart contract data
results/dashboard.png           # rendered 2×3 dashboard
```

## Method notes and references

- The auxiliary-loss router follows the load-balancing loss style popularized by the Switch Transformer: Fedus, Zoph, and Shazeer, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, 2021/2022.
- The aux-free router uses the sign-based expert-bias update style described in the *DeepSeek-V3 Technical Report* (2024). No literature numerical constants are used as measured results; coefficients in `MoEConfig` are local experimental hyperparameters.
- Training FLOPs are analytical forward/backward counts: attention plus active expert FFN FLOPs per token, with backward approximated as 2× forward. They are intended for controlled comparisons within this repository, not as a hardware-profiler measurement.

## Limitations

- **Synthetic tasks only.** The domains are controlled and interpretable, but they do not represent natural language or web-scale code.
- **Small scale.** A 4-layer/8-expert model can distribute or redundantly encode computations in ways large production MoEs do not.
- **Single seed.** All four models share seed 1234 for controlled comparison, but no seed variance or confidence interval is estimated.
- **Small evaluation domains.** Arithmetic and pattern-copy test splits are especially small; ablation therefore uses all splits for statistical power, as documented above.
- **MPS/CPU measurements, not CUDA datacenter inference.** Training here ran on Apple MPS; throughput was measured on CPU with a sparse execution path. The efficiency frontier is honest for this implementation and machine, but absolute throughput does not transfer to optimized CUDA MoE kernels.
- **Capacity dropping is part of the router.** Routing-share panels measure top-k routing assignments. At capacity factor 1.5 some assignments are dropped during execution; this is standard capacity-constrained MoE behavior but should be kept in mind when interpreting shares as completed expert computation.
