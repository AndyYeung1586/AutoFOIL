"""AutoFOIL example: plot dataset distributions.

Plots an achieved XFOIL dataset against the intended Sobol sampling for a
given airfoil directory. Data paths are supplied explicitly; nothing is tied
to a particular campaign.

    python examples/plot_dataset.py \
        --data path/to/polars.xlsx \
        --airfoils examples/data/LRe_airfoils \
        [--ham2d path/to/second.xlsx] \
        [--out-dir figure]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.xfoil_plotter import (  # noqa: E402
    generate_intended_cases,
    plot_dataset_distribution,
    plot_dataset_only,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True,
                        help="Excel file with the achieved XFOIL dataset")
    parser.add_argument("--airfoils", required=True,
                        help="airfoil directory used for the intended sampling")
    parser.add_argument("--ham2d", default=None,
                        help="optional second dataset Excel file")
    parser.add_argument("--out-dir", default="figure",
                        help="directory for the generated figures")
    parser.add_argument("--tag", default="dataset",
                        help="prefix for the generated figure filenames")
    args = parser.parse_args()

    df = pd.read_excel(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")
    for col in ["mach", "rn", "ncrit"]:
        print(f"  {col}: min={df[col].min()}, max={df[col].max()}")

    print("Generating intended sampling ...")
    intended, _ = generate_intended_cases(args.airfoils)
    plot_dataset_distribution(df, intended, out_dir=args.out_dir,
                              tag=args.tag)

    if args.ham2d:
        ham2d = pd.read_excel(args.ham2d)
        print(f"Loaded {len(ham2d)} rows from {args.ham2d}")
        plot_dataset_only(ham2d, out_dir=args.out_dir, tag=f"{args.tag}_second")


if __name__ == "__main__":
    main()
