"""AutoFOIL example: visualize the configured Sobol run-matrix space.

Pure numpy/matplotlib - runs anywhere (incl. WSL). Draws the (mach, Re,
Ncrit) distributions a SobolSpace-backed campaign would actually run.

Figure saved to examples/figure/sobol_space.png (gitignored).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.plotting_utils import grid_lines, label_font, title_font  # noqa: E402
from src.xfoil_sampler import SobolSpace  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figure"

N_SAMPLES = 512
SEED = 1984

# same space as sweep.py::sobol_sweep()
SPACE = SobolSpace(
    mach=(0.1, 0.3),
    ncrit=(1.0, 6.0),
    rn=(25_000, 500_000),    # absolute Re range, independent of mach
    seed=SEED,
)


def main():
    print(SPACE)
    mach, rn, ncrit = SPACE.sample(N_SAMPLES)

    m_lo, m_hi = SPACE.mach
    n_lo, n_hi = SPACE.ncrit
    r_lo, r_hi = SPACE.rn

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Sobol Space (n={N_SAMPLES}, seed={SEED})", **title_font)

    axes[0].scatter(mach, rn, c='k', s=12)
    axes[0].set_xlabel("Mach Number", **label_font)
    axes[0].set_ylabel("Reynolds Number", **label_font)
    axes[0].set_xlim([m_lo, m_hi])
    axes[0].set_ylim([r_lo, r_hi])
    grid_lines(axes[0])

    axes[1].scatter(mach, ncrit, c='k', s=12)
    axes[1].set_xlabel("Mach Number", **label_font)
    axes[1].set_ylabel("Ncrit", **label_font)
    axes[1].set_xlim([m_lo, m_hi])
    axes[1].set_ylim([n_lo, n_hi])
    grid_lines(axes[1])

    axes[2].scatter(rn, ncrit, c='k', s=12)
    axes[2].set_xlabel("Reynolds Number", **label_font)
    axes[2].set_ylabel("Ncrit", **label_font)
    axes[2].set_xlim([r_lo, r_hi])
    axes[2].set_ylim([n_lo, n_hi])
    grid_lines(axes[2])

    plt.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "sobol_space.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return


if __name__ == "__main__":
    main()
