"""Figure helpers for the reports. Every function saves a PNG into results/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR
from .preprocessing import histogram, to_gray

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "font.size": 9})


def _save(fig, name: str, out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def before_after_histograms(pairs: list[tuple[str, np.ndarray, np.ndarray]], name: str, title: str = "") -> Path:
    """Rows of (label, before, after) images with their grey histograms."""
    n = len(pairs)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.6 * n), squeeze=False)
    for r, (label, before, after) in enumerate(pairs):
        for c, (img, tag) in enumerate(((before, "before"), (after, "after"))):
            axes[r, 2 * c].imshow(img)
            axes[r, 2 * c].set_title(f"{label} {tag}")
            axes[r, 2 * c].axis("off")
            h = histogram(to_gray(img), 64)
            axes[r, 2 * c + 1].bar(np.arange(64) * 4, h, width=4, color="0.3")
            axes[r, 2 * c + 1].set_xlim(0, 256)
            axes[r, 2 * c + 1].set_title(f"grey histogram {tag}")
    if title:
        fig.suptitle(title)
    return _save(fig, name)


def bar_accuracy(labels: list[str], values: list[float], name: str, ylabel: str = "VAL accuracy", title: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels)), 3.5))
    bars = ax.bar(range(len(labels)), values, color="#4C72B0")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.15 if values else 1)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    if title:
        ax.set_title(title)
    return _save(fig, name)


def lines_vs_k(curves: dict[str, dict[int, float]], name: str, xlabel: str = "K", ylabel: str = "VAL accuracy", title: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, pts in curves.items():
        ks = sorted(pts)
        ax.plot(ks, [pts[k] for k in ks], marker="o", label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    return _save(fig, name)


def confusion(cm: np.ndarray, class_names: list[str], name: str, title: str = "", normalise: bool = True) -> Path:
    cm = np.asarray(cm, dtype=np.float64)
    if normalise:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title or name)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, name)


def image_grid(items: list[tuple[str, np.ndarray]], name: str, ncols: int = 4, cmap: str | None = None, title: str = "") -> Path:
    n = len(items)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (label, img) in zip(axes.ravel(), items):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(label, fontsize=8)
    if title:
        fig.suptitle(title)
    return _save(fig, name)


def histogram_panels(rows: list[tuple[str, list[tuple[str, np.ndarray]]]], name: str, title: str = "") -> Path:
    """Each row: (row label, [(panel title, 1-D histogram), ...]); first panel may be an image."""
    nrows, ncols = len(rows), max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    for r, (label, panels) in enumerate(rows):
        for c, (ptitle, data) in enumerate(panels):
            ax = axes[r, c]
            if data.ndim >= 2:
                ax.imshow(data)
                ax.axis("off")
            else:
                ax.bar(np.arange(len(data)), data, color="0.3", width=1.0)
            ax.set_title(f"{label}: {ptitle}" if c == 0 else ptitle, fontsize=8)
        for c in range(len(panels), ncols):
            axes[r, c].axis("off")
    if title:
        fig.suptitle(title)
    return _save(fig, name)


def scatter_accuracy_vs_cost(points: list[dict], name: str, xlabel: str = "cost", ylabel: str = "TEST accuracy", title: str = "", logx: bool = True) -> Path:
    """points: dicts with keys label, x, y, group."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    groups = sorted({p["group"] for p in points})
    cmap = plt.get_cmap("tab10")
    for gi, g in enumerate(groups):
        pts = [p for p in points if p["group"] == g]
        ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], label=g, color=cmap(gi % 10), s=35)
        for p in pts:
            ax.annotate(p["label"], (p["x"], p["y"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    if title:
        ax.set_title(title)
    return _save(fig, name)


def curves(history: dict[str, list[float]], name: str, title: str = "") -> Path:
    """Training / validation curves: keys like train_loss, val_loss, train_acc, val_acc."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for key, series in history.items():
        ax = axes[0] if "loss" in key else axes[1]
        ax.plot(range(1, len(series) + 1), series, marker=".", label=key)
    axes[0].set_title("loss")
    axes[1].set_title("accuracy / metric")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title)
    return _save(fig, name)
