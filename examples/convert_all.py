"""AutoFOIL example: merge a folder of XFOIL polars into one Tecplot file.

Every polar becomes its own Tecplot ZONE, named after the polar file, so the
curves stay separately selectable. Runs anywhere (no XFOIL executable needed).

    python examples/convert_all.py [polar_folder] [out_file]

Defaults:
    polar_folder = examples/polar_outputs/LRe_airfoils
    out_file     = examples/polar_outputs/LRe_airfoils_tecplot.dat
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.convert_XFOIL_polar_to_tecplot import extract_all_polars  # noqa: E402

POLAR_DIR = _REPO / "examples" / "polar_outputs" / "re60k"
OUT_FILE = _REPO / "examples" / "polar_outputs" / "re60k.dat"


def main():
    polar_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else POLAR_DIR
    out_file = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_FILE

    n_zones = extract_all_polars(polar_dir, out_file)
    print(f"Merged {n_zones} polar(s) from {polar_dir}")
    print(f"Tecplot file written to {out_file}")
    return


if __name__ == "__main__":
    main()
