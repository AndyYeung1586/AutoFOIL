"""AutoFOIL example: fit airfoil coordinates to CST/Chebyshev coefficients.

Uses AutoFOIL's bundled fit_spline module (CST parameterization).
Runs anywhere (incl. WSL).

    python examples/fit_spline.py

Figure saved to examples/figure/fit_spline_NACA0012.png (gitignored).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src import fit_spline as fs  # noqa: E402

AIRFOIL = Path(__file__).resolve().parent / "data" / "NACA0012.txt"
FIG_DIR = Path(__file__).resolve().parent / "figure"

DEG = 8


def main():
    # 1. fit coordinates -> CST coefficients
    curve_data, [[lwr_corr, upr_corr], _, angle, [lwr_err, upr_err]] = \
        fs.fit_spline(str(AIRFOIL), deg=DEG)

    # 2. reconstruct coordinates from the coefficients
    coords = fs.get_airfoil(curve_data, deg=DEG, n_points=200)

    print(f"CST fit of {AIRFOIL.name} (deg={DEG}):")
    print(f"  correlation factor (lower, upper): {lwr_corr:.2f}, {upr_corr:.2f}")
    print(f"  mean abs error (lower, upper):     {lwr_err:.3e}, {upr_err:.3e}")
    print(f"  de-rotation angle [deg]:           {angle:.2f}")
    print(f"  zeta (TE thickness):               {curve_data['zeta']:.4f}")

    # 3. compare original vs reconstructed
    raw = pd.read_csv(AIRFOIL, header=None, sep=r'\s+', names=['x/c', 'y/c'])

    plt.figure(figsize=(8, 4))
    plt.plot(raw['x/c'], raw['y/c'], 'k', linewidth=2, label='original')
    plt.plot(coords['x/c'], coords['y/c'], 'r--', linewidth=1.5, label='CST fit')
    plt.axis('equal')
    plt.grid()
    plt.legend()
    plt.xlabel('x/c')
    plt.ylabel('y/c')
    plt.title('NACA0012 - CST/Chebyshev fit')
    plt.tight_layout()

    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "fit_spline_NACA0012.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")
    return


if __name__ == "__main__":
    main()
