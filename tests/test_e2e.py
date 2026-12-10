"""Fast end-to-end smoke test: run_all --quick --epochs 1 must produce the
three result artifacts (metrics.json, chart_data.json, dashboard.png) with a
valid 6-panel chart contract."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_run_all_quick_end_to_end(tmp_path):
    out = tmp_path / "results"
    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "run_all.py"),
        "--quick",
        "--epochs", "1",
        "--device", "cpu",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=560, cwd=ROOT)
    assert proc.returncode == 0, f"run_all failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"

    metrics_path = out / "metrics.json"
    chart_path = out / "chart_data.json"
    dash_path = out / "dashboard.png"
    assert metrics_path.exists(), "metrics.json missing"
    assert chart_path.exists(), "chart_data.json missing"
    assert dash_path.exists() and dash_path.stat().st_size > 50_000

    metrics = json.loads(metrics_path.read_text())
    for name in ("aux_free", "aux_loss", "dense", "aux_free_top1"):
        assert name in metrics["training"]
        assert 0.0 <= metrics["training"][name]["test_acc"] <= 1.0
    assert len(metrics["efficiency"]) == 6
    assert len(metrics["routing"]["mutual_information_bits"]) == 4

    chart = json.loads(chart_path.read_text())
    assert len(chart["panels"]) == 6
    kinds = [p["kind"] for p in chart["panels"]]
    assert kinds == ["heatmap", "bar", "line", "twin", "bar", "scatter"]
    for i, p in enumerate(chart["panels"]):
        assert p["title"].startswith(f"({'abcdef'[i]})"), p["title"]
