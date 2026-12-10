#!/usr/bin/env python3
"""Shared dashboard renderer for all projects1 research repos.

Reads a ``chart_data.json`` conforming to ``_shared/CHART_CONTRACT.md`` and
renders a 2x3 panel grid to ``results/dashboard.png``.

Usage:
    python render_dashboard.py [--input results/chart_data.json]
                               [--output results/dashboard.png]

Dependencies: matplotlib, numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

PALETTE = [
    "#C83E4D",  # crimson
    "#33658A",  # steel blue
    "#2A9D8F",  # teal
    "#E09F3E",  # warm amber
    "#5E548E",  # indigo
    "#6C757D",  # slate
    "#E76F51",  # coral
]

GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#D1D5DB"
TEXT_DARK = "#111827"
TEXT_MID = "#374151"
TEXT_SOFT = "#4B5563"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "paper_steel", ["#FFFFFF", "#9FB8CE", "#33658A", "#1E3A52"]
)

KNOWN_KINDS = {"line", "bar", "twin", "heatmap", "scatter", "pie", "dist", "network"}


# ---------------------------------------------------------------- validation
class ChartValidationError(ValueError):
    """Raised when chart_data.json violates the shared contract."""


def _fail(panel_idx: int, panel: dict, msg: str) -> None:
    title = panel.get("title", "?") if isinstance(panel, dict) else "?"
    kind = panel.get("kind", "?") if isinstance(panel, dict) else "?"
    raise ChartValidationError(f"panel {panel_idx} (kind={kind!r}, title={title!r}): {msg}")


def _validate_panel(idx: int, p: dict) -> None:
    kind = p.get("kind")
    if kind not in KNOWN_KINDS:
        _fail(idx, p, f"unknown kind {kind!r}; expected one of {sorted(KNOWN_KINDS)}")
    if "title" not in p:
        _fail(idx, p, "missing required 'title'")

    if kind == "line":
        series = p.get("series")
        if not series:
            _fail(idx, p, "'series' must be a non-empty list")
        for s in series:
            if len(s.get("x", [])) != len(s.get("y", [])):
                _fail(
                    idx,
                    p,
                    f"line series {s.get('name', '?')!r}: x has length "
                    f"{len(s.get('x', []))} but y has length {len(s.get('y', []))}",
                )
    elif kind == "bar":
        groups = p.get("groups")
        series = p.get("series")
        if not groups or not series:
            _fail(idx, p, "'groups' and 'series' must be non-empty lists")
        for s in series:
            if len(s.get("values", [])) != len(groups):
                _fail(
                    idx,
                    p,
                    f"bar series {s.get('name', '?')!r}: {len(s.get('values', []))} values "
                    f"for {len(groups)} groups",
                )
    elif kind == "twin":
        groups = p.get("groups")
        if not groups:
            _fail(idx, p, "'groups' must be a non-empty list")
        for key in ("bars", "line"):
            node = p.get(key)
            if not node:
                _fail(idx, p, f"missing '{key}' series")
            if len(node.get("values", [])) != len(groups):
                _fail(
                    idx,
                    p,
                    f"twin '{key}' series: {len(node.get('values', []))} values "
                    f"for {len(groups)} groups",
                )
    elif kind == "heatmap":
        matrix = p.get("matrix")
        xl = p.get("x_labels", [])
        yl = p.get("y_labels", [])
        if not matrix or not xl or not yl:
            _fail(idx, p, "'matrix', 'x_labels' and 'y_labels' must be non-empty")
        if len(matrix) != len(yl):
            _fail(idx, p, f"matrix has {len(matrix)} rows but {len(yl)} y_labels")
        for r, row in enumerate(matrix):
            if len(row) != len(xl):
                _fail(idx, p, f"matrix row {r} has {len(row)} cols but {len(xl)} x_labels")
    elif kind == "scatter":
        pts = p.get("points")
        if not pts:
            _fail(idx, p, "'points' must be a non-empty list")
        for j, pt in enumerate(pts):
            if "x" not in pt or "y" not in pt:
                _fail(idx, p, f"scatter point {j} missing x or y")
    elif kind == "pie":
        slices = p.get("slices")
        if not slices:
            _fail(idx, p, "'slices' must be a non-empty list")
        for j, sl in enumerate(slices):
            if "label" not in sl or "value" not in sl:
                _fail(idx, p, f"pie slice {j} missing label or value")
    elif kind == "dist":
        edges = p.get("bin_edges")
        counts = p.get("counts")
        if not edges or len(edges) < 2:
            _fail(idx, p, "'bin_edges' must contain at least 2 endpoints")
        if not counts:
            _fail(idx, p, "'counts' must be a non-empty list")
        if len(edges) != len(counts) + 1:
            _fail(
                idx,
                p,
                f"bin_edges has length {len(edges)} but counts has length "
                f"{len(counts)} (expected bin_edges = counts + 1)",
            )
    elif kind == "network":
        nodes = p.get("nodes")
        if not nodes:
            _fail(idx, p, "'nodes' must be a non-empty list")
        ids = {n.get("id") for n in nodes}
        if len(ids) != len(nodes):
            _fail(idx, p, "duplicate node ids")
        for j, e in enumerate(p.get("edges", [])):
            src, tgt = e.get("source"), e.get("target")
            if src not in ids or tgt not in ids:
                _fail(
                    idx,
                    p,
                    f"network edge {j} ({src!r} -> {tgt!r}) references a node id "
                    f"that does not exist in 'nodes'",
                )


def validate_chart_data(data: dict) -> None:
    """Validate a parsed chart_data.json against the shared contract."""
    panels = data.get("panels")
    if not isinstance(panels, list):
        raise ChartValidationError("'panels' must be a list of 6 panel objects")
    if len(panels) != 6:
        raise ChartValidationError(
            f"exactly 6 panels required, got {len(panels)}"
        )
    for i, p in enumerate(panels):
        if not isinstance(p, dict):
            raise ChartValidationError(f"panel {i} is not an object")
        _validate_panel(i, p)


# ------------------------------------------------------------------- style
def _style_ax(ax: plt.Axes, panel: dict) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_SOFT, labelsize=7.5, width=0.8, length=3)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.6, linestyle=(0, (4, 3)), alpha=0.85)
    title = "\n".join(textwrap.wrap(panel["title"], width=38)) if len(panel["title"]) > 42 else panel["title"]
    ax.set_title(title, fontsize=10, fontweight="bold", color=TEXT_DARK, loc="left", pad=8)
    if panel.get("x_label"):
        ax.set_xlabel(panel["x_label"], fontsize=8.5, color=TEXT_MID)
    if panel.get("y_label"):
        ax.set_ylabel(panel["y_label"], fontsize=8.5, color=TEXT_MID)


def _apply_scales(ax: plt.Axes, panel: dict) -> None:
    from matplotlib.ticker import NullFormatter
    if panel.get("x_scale") == "log":
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
    if panel.get("y_scale") == "log":
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())


def _legend(ax: plt.Axes, handles: list | None = None, labels: list | None = None, **kw) -> None:
    if handles is None:
        leg = ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor=GRID_COLOR, **kw)
    else:
        leg = ax.legend(handles, labels, fontsize=7.5, frameon=True, facecolor="white",
                        edgecolor=GRID_COLOR, **kw)
    if leg is not None:
        leg.get_frame().set_linewidth(0.8)


def _fmt_num(v: float) -> str:
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    if av == 0:
        return "0"
    return f"{v:.3g}"


# ------------------------------------------------------------------ panels
def _draw_line(ax: plt.Axes, p: dict) -> None:
    _style_ax(ax, p)
    extrema = []  # (x, y, tag, color, series_i)
    for i, s in enumerate(p["series"]):
        color = s.get("color", PALETTE[i % len(PALETTE)])
        x = np.asarray(s["x"], dtype=float)
        y = np.asarray(s["y"], dtype=float)
        ls = (0, (5, 3)) if s.get("dashed") else "-"
        ax.plot(x, y, color=color, linewidth=1.8, linestyle=ls, marker="o",
                markersize=2.6, label=s.get("name"), zorder=3)
        if s.get("annotate_extrema") and len(y) >= 2:
            i_min, i_max = int(np.argmin(y)), int(np.argmax(y))
            for j, tag in ((i_min, "min"), (i_max, "max")):
                if i_min == i_max and tag == "max":
                    continue
                extrema.append((x[j], y[j], tag, color, i))
    _apply_scales(ax, p)
    if extrema:
        bbox = ax.bbox
        for x_v, y_v, tag, color, si in extrema:
            ax.scatter([x_v], [y_v], s=42, facecolor="white",
                       edgecolor=color, linewidth=1.6, zorder=4)
            try:
                px, py = ax.transData.transform((x_v, y_v))
                fx = (px - bbox.x0) / max(bbox.width, 1)
                fy = (py - bbox.y0) / max(bbox.height, 1)
            except Exception:
                fx = fy = 0.5
            ha = "left" if fx < 0.14 else "right" if fx > 0.86 else "center"
            dx = 7 if ha == "left" else -7 if ha == "right" else 0
            if tag == "max":
                if fy > 0.80:
                    dy, va = -(14 + 9 * si), "top"
                else:
                    dy, va = 10 + 9 * si, "bottom"
            else:
                if fy < 0.20:
                    dy, va = 10 + 9 * si, "bottom"
                else:
                    dy, va = -(12 + 9 * si), "top"
            ax.annotate(f"{tag} {_fmt_num(float(y_v))}", (x_v, y_v),
                        xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=7, color=color, zorder=5,
                        annotation_clip=False)
    if any(s.get("name") for s in p["series"]):
        _legend(ax)


def _draw_bar(ax: plt.Axes, p: dict) -> None:
    _style_ax(ax, p)
    groups = p["groups"]
    series = p["series"]
    n_g, n_s = len(groups), len(series)
    x = np.arange(n_g)
    width = min(0.8 / max(n_s, 1), 0.38)
    offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * width
    ymax = 0.0
    for i, s in enumerate(series):
        color = s.get("color", PALETTE[i % len(PALETTE)])
        vals = np.asarray(s["values"], dtype=float)
        ymax = max(ymax, float(np.max(vals)))
        bars = ax.bar(x + offsets[i], vals, width * 0.88, color=color,
                      label=s.get("name"), zorder=3)
        for rect, v in zip(bars, vals):
            ax.annotate(_fmt_num(float(v)), (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.8, color=TEXT_MID)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in groups], fontsize=7.5)
    ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1.0)
    _apply_scales(ax, p)
    if any(s.get("name") for s in series) and n_s > 1:
        _legend(ax)


def _draw_twin(ax: plt.Axes, p: dict) -> None:
    _style_ax(ax, p)
    groups = p["groups"]
    x = np.arange(len(groups))
    bars, line = p["bars"], p["line"]
    bvals = np.asarray(bars["values"], dtype=float)
    lvals = np.asarray(line["values"], dtype=float)
    bcolor = bars.get("color", PALETTE[1])
    lcolor = line.get("color", PALETTE[0])
    width = min(0.55, 0.8 / max(len(groups) / 3.0, 1))
    h1 = ax.bar(x, bvals, width, color=bcolor, alpha=0.85, label=bars.get("name"), zorder=3)
    ax.set_ylim(0, float(np.max(bvals)) * 1.25 if np.max(bvals) > 0 else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in groups], fontsize=7.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_color(SPINE_COLOR)
    ax2.spines["right"].set_color(lcolor)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.tick_params(colors=TEXT_SOFT, labelsize=7.5, width=0.8, length=3)
    ax2.spines["right"].set_visible(True)
    h2, = ax2.plot(x, lvals, color=lcolor, linewidth=1.9, marker="o", markersize=3.5,
                   label=line.get("name"), zorder=4)
    ax2.set_ylim(0, float(np.max(lvals)) * 1.25 if np.max(lvals) > 0 else 1.0)
    if p.get("y2_label"):
        ax2.set_ylabel(p["y2_label"], fontsize=8.5, color=TEXT_MID)
    for xi, v in zip(x, lvals):
        ax2.annotate(_fmt_num(float(v)), (xi, v), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=6.8, color=lcolor,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
    handles = [h1, h2]
    labels = [bars.get("name") or "bars", line.get("name") or "line"]
    _legend(ax, handles, labels, loc="upper left")
    ax2.grid(False)


def _draw_heatmap(ax: plt.Axes, p: dict) -> None:
    matrix = np.asarray(p["matrix"], dtype=float)
    im = ax.imshow(matrix, cmap=HEATMAP_CMAP, aspect="auto")
    ax.set_xticks(np.arange(len(p["x_labels"])))
    ax.set_yticks(np.arange(len(p["y_labels"])))
    ax.set_xticklabels([str(v) for v in p["x_labels"]], fontsize=7.5, color=TEXT_SOFT)
    ax.set_yticklabels([str(v) for v in p["y_labels"]], fontsize=7.5, color=TEXT_SOFT)
    ax.set_facecolor("white")
    title = "\n".join(textwrap.wrap(p["title"], width=38)) if len(p["title"]) > 42 else p["title"]
    ax.set_title(title, fontsize=10, fontweight="bold", color=TEXT_DARK, loc="left", pad=8)
    if p.get("x_label"):
        ax.set_xlabel(p["x_label"], fontsize=8.5, color=TEXT_MID)
    if p.get("y_label"):
        ax.set_ylabel(p["y_label"], fontsize=8.5, color=TEXT_MID)
    fmt = p.get("value_format", ".2f")
    vmin, vmax = float(np.min(matrix)), float(np.max(matrix))
    span = (vmax - vmin) or 1.0
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            v = matrix[r, c]
            frac = (v - vmin) / span
            txt_color = "white" if frac > 0.55 else TEXT_DARK
            ax.text(c, r, format(v, fmt), ha="center", va="center",
                    fontsize=6.8, color=txt_color)
    ax.tick_params(width=0.8, length=3)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(0.8)
    ax.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(matrix.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7, colors=TEXT_SOFT, width=0.6, length=2.5)
    cbar.outline.set_color(SPINE_COLOR)
    cbar.outline.set_linewidth(0.8)


def _draw_scatter(ax: plt.Axes, p: dict) -> None:
    _style_ax(ax, p)
    pts = p["points"]
    xs = np.array([pt["x"] for pt in pts], dtype=float)
    ys = np.array([pt["y"] for pt in pts], dtype=float)
    if p.get("connect_in_x_order") and len(pts) > 1:
        order = np.argsort(xs)
        ax.plot(xs[order], ys[order], color=SLATE_LINE, linewidth=1.1,
                linestyle=(0, (4, 3)), alpha=0.8, zorder=2)
    for i, pt in enumerate(pts):
        color = pt.get("color", PALETTE[i % len(PALETTE)])
        size = pt.get("size", 60)
        ax.scatter([pt["x"]], [pt["y"]], s=size, color=color, edgecolor="white",
                   linewidth=1.0, zorder=3)
    # headroom for labels
    xpad = (xs.max() - xs.min()) * 0.12 or 1.0
    ypad = (ys.max() - ys.min()) * 0.16 or 1.0
    ax.set_xlim(xs.min() - xpad, xs.max() + xpad)
    ax.set_ylim(ys.min() - ypad, ys.max() + ypad)
    _apply_scales(ax, p)

    # Greedy collision-avoiding label placement in display space: walk points
    # left-to-right and pick the first candidate offset that does not overlap
    # an already-placed label rectangle.
    right_first = [(-12, 8), (-12, -15), (-13, 16), (-18, -6), (8, 7), (8, -14), (9, 15), (14, -6)]
    left_first = [(8, 7), (8, -14), (9, 15), (14, -6), (-12, 8), (-12, -15), (-13, 16), (-18, -6)]
    placed: list[tuple[float, float, float, float]] = []  # x0, y0, x1, y1 in display px
    order = sorted(range(len(pts)), key=lambda i: xs[i])
    for i in order:
        pt = pts[i]
        if not pt.get("label"):
            continue
        px, py = ax.transData.transform((pt["x"], pt["y"]))
        label = str(pt["label"])
        est_w = len(label) * 4.4 + 4  # approx px width at 7.2pt
        est_h = 10.0
        x0_ax, x1_ax = ax.transAxes.transform([(0, 0), (1, 0)])[:, 0]
        candidates = right_first if px > x0_ax + 0.55 * (x1_ax - x0_ax) else left_first
        chosen = candidates[0]
        for dx, dy in candidates:
            cx = px + dx
            cy = py + dy
            x0 = cx if dx >= 0 else cx - est_w
            y0 = cy if dy >= 0 else cy - est_h
            rect = (x0 - 2, y0 - 2, x0 + est_w + 2, y0 + est_h + 2)
            collision = any(
                rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1]
                for r in placed
            )
            if not collision:
                chosen = (dx, dy)
                placed.append(rect)
                break
        dx, dy = chosen
        ha = "left" if dx >= 0 else "right"
        ax.annotate(label, (pt["x"], pt["y"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.2, color=TEXT_MID, ha=ha,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.4),
                    zorder=5)


SLATE_LINE = "#6C757D"


def _draw_pie(ax: plt.Axes, p: dict) -> None:
    slices = p["slices"]
    values = np.array([s["value"] for s in slices], dtype=float)
    labels = [s["label"] for s in slices]
    colors = [s.get("color", PALETTE[i % len(PALETTE)]) for i, s in enumerate(slices)]
    total = float(values.sum()) or 1.0

    def autopct(pct: float) -> str:
        return f"{pct:.0f}%" if pct >= 5 else ""

    wedges, _texts, autotexts = ax.pie(
        values, colors=colors, startangle=90, counterclock=False,
        autopct=autopct, pctdistance=0.78,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.6),
    )
    for at in autotexts:
        at.set_fontsize(7.5)
        at.set_color("white")
        at.set_fontweight("bold")
    title = "\n".join(textwrap.wrap(p["title"], width=38)) if len(p["title"]) > 42 else p["title"]
    ax.set_title(title, fontsize=10, fontweight="bold", color=TEXT_DARK, loc="left", pad=8)
    ax.legend(wedges, [f"{l} ({v / total * 100:.0f}%)" for l, v in zip(labels, values)],
              loc="center left", bbox_to_anchor=(0.97, 0.5), fontsize=7.5,
              frameon=True, facecolor="white", edgecolor=GRID_COLOR)


def _draw_dist(ax: plt.Axes, p: dict) -> None:
    _style_ax(ax, p)
    edges = np.asarray(p["bin_edges"], dtype=float)
    counts = np.asarray(p["counts"], dtype=float)
    centers = (edges[:-1] + edges[1:]) / 2.0
    widths = edges[1:] - edges[:-1]
    ax.bar(centers, counts, width=widths * 0.92, color=PALETTE[1], alpha=0.85, zorder=3)
    ax.set_ylim(0, float(counts.max()) * 1.30 if counts.max() > 0 else 1.0)
    ymax = ax.get_ylim()[1]
    for i, m in enumerate(p.get("markers", [])):
        color = PALETTE[i % len(PALETTE)] if i else PALETTE[0]
        ax.axvline(m["x"], color=color, linewidth=1.4, linestyle=(0, (5, 3)), zorder=4)
        ax.annotate(str(m.get("label", "")), (m["x"], ymax * 0.97),
                    xytext=(4 + i * 2, 0), textcoords="offset points",
                    fontsize=7.2, color=color, va="top", ha="left", rotation=0)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.6, linestyle=(0, (4, 3)), alpha=0.85)


def _draw_network(ax: plt.Axes, p: dict) -> None:
    nodes = {n["id"]: n for n in p["nodes"]}
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    title = "\n".join(textwrap.wrap(p["title"], width=38)) if len(p["title"]) > 42 else p["title"]
    ax.set_title(title, fontsize=10, fontweight="bold", color=TEXT_DARK, loc="left", pad=8)

    def node_draw_size(n: dict) -> float:
        return float(n.get("size", 30)) * 10.0

    for e in p.get("edges", []):
        s, t = nodes[e["source"]], nodes[e["target"]]
        weight = float(e.get("weight", 0.5))
        critical = bool(e.get("critical"))
        color = PALETTE[0] if critical else SLATE_LINE
        lw = 0.7 + 3.0 * min(max(weight, 0.0), 1.5)
        s_area = node_draw_size(s)
        t_area = node_draw_size(t)
        shrink_a = float(np.sqrt(s_area / np.pi) * 0.62)
        shrink_b = float(np.sqrt(t_area / np.pi) * 0.72 + 2)
        ax.annotate(
            "",
            xy=(t["x"], t["y"]), xytext=(s["x"], s["y"]),
            arrowprops=dict(
                arrowstyle="-|>", mutation_scale=9 + 6 * weight,
                color=color, lw=lw, alpha=0.95 if critical else 0.55,
                shrinkA=shrink_a, shrinkB=shrink_b,
                connectionstyle="arc3,rad=0.06",
            ),
            zorder=2,
        )
    label_offsets = [(8, 6), (8, -10), (-10, 8), (-12, -12), (10, 0)]
    for i, n in enumerate(p["nodes"]):
        group = int(n.get("group", 0))
        color = n.get("color", PALETTE[group % len(PALETTE)])
        area = node_draw_size(n)
        ax.scatter([n["x"]], [n["y"]], s=area, color=color, edgecolor="white",
                   linewidth=1.4, zorder=3)
        label = n.get("label", n["id"])
        dx, dy = label_offsets[i % len(label_offsets)]
        ax.annotate(str(label), (n["x"], n["y"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, color=TEXT_MID,
                    zorder=4)


DRAWERS = {
    "line": _draw_line,
    "bar": _draw_bar,
    "twin": _draw_twin,
    "heatmap": _draw_heatmap,
    "scatter": _draw_scatter,
    "pie": _draw_pie,
    "dist": _draw_dist,
    "network": _draw_network,
}


# ------------------------------------------------------------------- render
def render_dashboard(data: dict, output: str | Path) -> Path:
    """Render validated chart data to a 2x3 dashboard PNG."""
    validate_chart_data(data)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(20.0, 11.3), dpi=150, facecolor="white")
    gs = fig.add_gridspec(
        2, 3, wspace=0.30, hspace=0.46,
        left=0.045, right=0.978, top=0.885, bottom=0.075,
    )
    for i, panel in enumerate(data["panels"]):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        DRAWERS[panel["kind"]](ax, panel)

    title = data.get("title", "Dashboard")
    fig.suptitle(title, x=0.045, y=0.972, ha="left", fontsize=15,
                 fontweight="bold", color=TEXT_DARK)
    footer = f"generated_at: {data.get('generated_at', 'unknown')}  ·  project: {data.get('project', '?')}"
    fig.text(0.978, 0.014, footer, ha="right", va="bottom", fontsize=7.5, color=TEXT_SOFT)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a projects1 chart_data.json dashboard.")
    parser.add_argument("--input", default="results/chart_data.json", help="path to chart_data.json")
    parser.add_argument("--output", default="results/dashboard.png", help="output PNG path")
    args = parser.parse_args(argv)

    src = Path(args.input)
    if not src.exists():
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    try:
        data = json.loads(src.read_text())
    except json.JSONDecodeError as e:
        print(f"error: invalid JSON in {src}: {e}", file=sys.stderr)
        return 2
    try:
        out = render_dashboard(data, args.output)
    except ChartValidationError as e:
        print(f"error: chart_data validation failed: {e}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
