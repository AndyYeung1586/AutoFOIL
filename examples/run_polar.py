"""AutoFOIL example: run a single XFOIL polar end-to-end.

    python examples/run_polar.py

"""
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src._paths import BIN_DIR
from src.run_xfoil import run_xfoil

AIRFOIL = _REPO / "examples" / "data" / "LRe_airfoils" / "sd7037.txt"
OUT_DIR = _REPO / "examples" / "polar_outputs" / "re60k"
EXEC_PATH = str(BIN_DIR / "xfoil.exe")   # change to a native binary if needed

MACH = 0.15
RE = 60000
NCRIT = 9
PANELS = 199


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Running XFOIL on {AIRFOIL} (Mach {MACH}, Re {RE:.0e}, Ncrit {NCRIT}) ...")

    run_xfoil(str(AIRFOIL), MACH, RE, NCRIT, str(OUT_DIR), PANELS, verbose=4, timeout=60, exec_path=EXEC_PATH)

    polars = sorted(p for p in OUT_DIR.glob("M*.txt")
                    if not p.stem.endswith("_bl"))
    if polars:
        print(f"\nPolar written to {polars[-1]}")
    else:
        print("\nNo polar produced - check the XFOIL output above for errors.")
    return


if __name__ == "__main__":
    main()
