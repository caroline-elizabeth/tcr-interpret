"""The two figures. Static PNGs: light surface, no interaction layer.

Palette follows a validated categorical order (slot 1 blue, slot 2 orange) for
the training curve, and a single-hue light->dark blue ramp for the confusion
matrix, which encodes magnitude.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e8e8e8"
SERIES_1 = "#257de0"   # blue
SERIES_2 = "#f47230"   # orange

# Sequential blue ramp, steps 100 -> 700, light = near zero.
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
     "#1757ac", "#0e3d7e"],
)

CHANCE = 1.0 / 6.0


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def plot_training_curve(history: dict, path: Path) -> None:
    """Two stacked panels sharing the epoch axis.

    Loss and accuracy are different measures on different scales, so they get
    their own panel -- never two y-axes on one plot.
    """
    ep = history["epoch"]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 6.0), sharex=True,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.18},
    )
    fig.patch.set_facecolor(SURFACE)

    ax1.plot(ep, history["train_loss"], color=SERIES_1, linewidth=2)
    ax1.plot(ep, history["val_loss"], color=SERIES_2, linewidth=2)
    ax1.set_ylabel("cross-entropy loss", color=TEXT_PRIMARY, fontsize=10)
    _style(ax1)
    # Direct labels at the line ends; orange sits below 3:1 on white, so the
    # label carries identity rather than the colour alone.
    ax1.annotate("train", (ep[-1], history["train_loss"][-1]),
                 xytext=(6, 0), textcoords="offset points",
                 color=TEXT_PRIMARY, fontsize=9, va="center")
    ax1.annotate("validation", (ep[-1], history["val_loss"][-1]),
                 xytext=(6, 0), textcoords="offset points",
                 color=TEXT_PRIMARY, fontsize=9, va="center")

    ax2.plot(ep, history["val_acc"], color=SERIES_1, linewidth=2)
    # Drawn across the data range only, so it stops short of its label.
    ax2.plot([ep[0], ep[-1]], [CHANCE, CHANCE], color=TEXT_SECONDARY,
             linewidth=1, linestyle=(0, (4, 3)))
    ax2.annotate(f"chance  {CHANCE*100:.1f}%", (ep[-1], CHANCE),
                 xytext=(6, 0), textcoords="offset points",
                 color=TEXT_SECONDARY, fontsize=9, va="center")
    ax2.set_ylabel("validation accuracy", color=TEXT_PRIMARY, fontsize=10)
    ax2.set_xlabel("epoch", color=TEXT_PRIMARY, fontsize=10)
    ax2.set_ylim(0, 1)
    _style(ax2)

    ax1.set_title("Training curve", color=TEXT_PRIMARY, fontsize=12,
                  loc="left", pad=10)
    fig.subplots_adjust(right=0.86)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm, labels, path: Path,
                   title: str = "Confusion matrix, held-out test set") -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    fig.patch.set_facecolor(SURFACE)

    vmax = cm.max() if cm.max() > 0 else 1
    ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=vmax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9,
                       color=TEXT_PRIMARY)
    ax.set_yticklabels(labels, fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel("predicted", color=TEXT_PRIMARY, fontsize=10)
    ax.set_ylabel("true", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, loc="left", pad=10)

    # Counts in every cell: the matrix is the table view.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark_cell = cm[i, j] > 0.70 * vmax
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="#ffffff" if dark_cell else TEXT_PRIMARY)

    ax.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(labels))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# Categorical slots 1-6, used for the six epitope classes. Identity is carried
# by a legend and not by colour alone.
EPITOPE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def plot_bottleneck_vs_position(model, sym_encoder, tokens, mask, epitopes,
                                labels, live_dims, path: Path) -> None:
    """Mean bottleneck activation against residue position, per epitope class.

    Solid = network. Dashed = symbolic surrogate. One panel per live dim.
    """
    import numpy as np
    import torch

    model.eval()
    with torch.no_grad():
        feats = model.residue_features(tokens, mask)
        B, L, F = feats.shape
        flat = feats.reshape(B * L, F)
        z_net = model.residue_encoder(flat).reshape(B, L, -1).numpy()
        try:
            sym_encoder.switch_to_symbolic()
            z_sym = sym_encoder(flat).reshape(B, L, -1).numpy()
        except Exception:
            z_sym = None

    m = mask.numpy()
    lengths = m.sum(axis=1)
    # Normalised position, so sequences of different length are comparable.
    nbins = 10
    edges = np.linspace(0, 1, nbins + 1)
    centres = (edges[:-1] + edges[1:]) / 2

    n = len(live_dims)
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 3.0 * n + 0.8), sharex=True)
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor(SURFACE)

    for ax, dim in zip(axes, live_dims):
        for ci, lab in enumerate(labels):
            sel = np.array([e == lab for e in epitopes])
            if not sel.any():
                continue
            colour = EPITOPE_COLORS[ci % len(EPITOPE_COLORS)]
            for arr, style, alpha in ((z_net, "-", 1.0), (z_sym, "--", 0.9)):
                if arr is None:
                    continue
                xs, ys = [], []
                for b in range(nbins):
                    vals = []
                    for i in np.where(sel)[0]:
                        Li = int(lengths[i])
                        if Li < 2:
                            continue
                        pos = np.arange(Li) / (Li - 1)
                        inb = (pos >= edges[b]) & (pos <= edges[b + 1])
                        if inb.any():
                            vals.append(arr[i, :Li, dim][inb].mean())
                    if vals:
                        xs.append(centres[b])
                        ys.append(float(np.mean(vals)))
                ax.plot(xs, ys, style, color=colour, linewidth=2, alpha=alpha,
                        label=lab if style == "-" else None)
        ax.set_ylabel(f"bottleneck dim{dim}", color=TEXT_PRIMARY, fontsize=10)
        _style(ax)

    axes[0].set_title(
        "Bottleneck activation vs residue position\n"
        "solid = network, dashed = symbolic surrogate (biophysical + position)",
        color=TEXT_PRIMARY, fontsize=11, loc="left", pad=10)
    axes[-1].set_xlabel("normalised residue position  (0 = N-terminal, 1 = C-terminal)",
                        color=TEXT_PRIMARY, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY,
                   ncol=3, loc="upper center")
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
