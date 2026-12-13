"""Plot dataset distribution of Mach, Re, and NCrit for the CRA xfoil dataset.

Shows the achieved distribution against the intended sampling drawn with the
same sampler configuration as the original CRA campaign (n=4096, seed=1984,
mach<=0.7 mask, 560 CRA_train airfoils), so missing coverage is visible.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .plotting_utils import (
    TICK_FONT_SIZE, grid_lines, label_font, title_font,
)
from .sweep import expand_airfoils
from .xfoil_sampler import generate_sobol_samples_with_airfoil

OUT_DIR = "figure"

# Same sampler configuration as the original CRA campaign
N_SAMPLES = 4096
SEED = 1984
START_IDX = 0
MAX_MACH_RUN = 0.7

ACHIEVED_COLOR = "deepskyblue"
INTENDED_COLOR = "black"

VARS = [
    ("mach", r"Mach number"),
    ("rn", r"Reynolds number"),
    ("ncrit", r"$\mathbf{N_{crit}}$"),
]


def generate_intended_cases(airfoil_dir):
    """Reproduce the case generation of the original CRA campaign."""
    airfoil_paths = expand_airfoils([airfoil_dir])
    mach, rn, ncrit, _ = generate_sobol_samples_with_airfoil(
        N_SAMPLES, airfoil_paths, seed=SEED, start_idx=START_IDX
    )
    n_drawn = len(mach)

    # skip cases beyond the transonic range (same mask as the CRA campaign)
    mask = mach <= MAX_MACH_RUN
    mach, rn, ncrit = mach[mask], rn[mask], ncrit[mask]
    skipped = n_drawn - len(mach)

    print(f"  Sampled {n_drawn} intended cases "
          f"({skipped} skipped with Mach > {MAX_MACH_RUN}, "
          f"{len(mach)} dispatched to xfoil)")
    return {"mach": mach, "rn": rn, "ncrit": ncrit}, n_drawn


def hist_edges(values, col, bins=40, lo=None, hi=None):
    """Bin edges fixed to nice bounds per variable: 250k steps for Re,
    otherwise spanning the data range."""
    if lo is None:
        lo, hi = values.min(), values.max()
    if col == "rn":
        top = np.ceil(max(hi, values.max()) / 250e3) * 250e3
        return np.arange(np.floor(lo / 250e3) * 250e3, top + 250e3, 250e3)
    return np.linspace(lo, hi, bins + 1)


def plot_hist_filled(ax, values, intended_vals, col,
                     facecolor="lightskyblue", edgecolor=ACHIEVED_COLOR,
                     intended_color=INTENDED_COLOR, label="XFOIL dataset",
                     intended_label="Intented Sampling", bins=40):
    """Histogram of achieved data binned over the tracked range, with the
    intended sampling histogram (same bin edges) plotted as an outline."""
    edges = hist_edges(values, col, bins,
                       lo=intended_vals.min() if intended_vals is not None else None,
                       hi=intended_vals.max() if intended_vals is not None else None)

    counts, _ = np.histogram(values, bins=edges)

    ax.fill_between(edges, np.append(counts, counts[-1]), step="post",
                    color=facecolor, alpha=1, zorder=2, label=label)

    ax.step(edges, np.append(counts, counts[-1]),
            where="post", color=edgecolor, linewidth=2, zorder=3)

    if intended_vals is not None:
        i_counts, _ = np.histogram(intended_vals, bins=edges)
        ax.step(edges, np.append(i_counts, i_counts[-1]),
                where="post", color=intended_color,
                linewidth=2, zorder=4, label=intended_label)
        top = max(counts.max(), i_counts.max())
    else:
        top = counts.max()

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, top * 1.05)


def plot_dataset_distribution(df, intended, out_dir=OUT_DIR, tag="dataset"):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Dataset Distribution vs Intended Sampling — {tag}",
                 y=1.02, **title_font)

    for ax, (col, xlabel) in zip(axes, VARS):
        plot_hist_filled(ax, df[col].to_numpy(), intended[col], col)

        ax.set_xlabel(xlabel, **label_font)
        ax.set_ylabel("Count", **label_font)
        grid_lines(ax)
        ax.legend(fontsize=TICK_FONT_SIZE, framealpha=1)

    plt.tight_layout()
    fname = os.path.join(out_dir, f"{tag}_distribution.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")

    col, xlabel = VARS[0]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    plot_hist_filled(ax, df[col].to_numpy(), intended[col], col)
    ax.set_xlabel(xlabel, **label_font)
    ax.set_ylabel("Count", **label_font)
    grid_lines(ax)
    ax.legend(fontsize=TICK_FONT_SIZE, framealpha=1)
    ax.set_title("Dataset Distribution — Mach Number", **title_font)

    plt.tight_layout()
    fname = os.path.join(out_dir, f"{tag}_hist_mach.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_dataset_only(df, out_dir=OUT_DIR, tag="dataset",
                      dataset_label="HAM2D dataset",
                      facecolor="pink", edgecolor="red"):
    """Distribution of a dataset with no intended-sampling overlay."""
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Dataset Distribution — {tag}", y=1.02, **title_font)

    for ax, (col, xlabel) in zip(axes, VARS):
        plot_hist_filled(ax, df[col].to_numpy(), None, col,
                         facecolor=facecolor, edgecolor=edgecolor,
                         label=dataset_label, intended_label=None)
        ax.set_xlabel(xlabel, **label_font)
        ax.set_ylabel("Count", **label_font)
        grid_lines(ax)
        ax.legend(fontsize=TICK_FONT_SIZE, framealpha=1)

    plt.tight_layout()
    fname = os.path.join(out_dir, f"{tag}_distribution.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")
