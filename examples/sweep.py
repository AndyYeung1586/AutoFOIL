"""AutoFOIL example: XFOIL sweep campaigns.

sobol_sweep() samples (Mach, Re, Ncrit, airfoil) cases from a configurable
SobolSpace. grid_sweep() runs the cartesian product of the sweep axes
instead. Both campaigns auto-arm the XFOIL watchdog (stale processes are
killed); the standalone monitor still works:
`python examples/job_monitor.py`.
"""
import sys
from functools import partial
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src._paths import BIN_DIR
EXEC_PATH = str(BIN_DIR / "xfoil.exe")   # change to a native binary if needed


def main():
    grid_sweep()
    # sobol_sweep()
    return


# ============================== Sobol Sweep ==============================
def sobol_sweep():
    import multiprocessing

    import numpy as np

    from src.run_xfoil import check_cases, check_polar_folder, run_list, split_cases
    from src.sweep import expand_airfoils
    from src.xfoil_job_monitor import start_monitor
    from src.xfoil_sampler import SobolSpace

    # ================================== Parameters ==================================
    # anchored to the checkout so the campaign works from any launch directory
    airfoil_coords_path = str(_REPO / 'examples' / 'data' / 'LRe_airfoils')
    polar_folder = str(_REPO / 'examples' / 'polar_outputs' / 'CRA_xfoil_1984')
    n_samples = 4096
    n_cores = 10
    panels = 199
    verbose = 1
    seed = 1984
    start_idx = 0

    # ============================== Sobol Sample Space ==============================
    space = SobolSpace(
        mach=(0.1, 0.3),            # low-subsonic mach range
        ncrit=(1.0, 6.0),
        rn=(25_000, 500_000),       # absolute Re range, independent of mach
        seed=seed,
        start_idx=start_idx,
    )
    print(f'{space}\n')

    # ============================== Compile Parameters ==============================
    airfoil_paths = expand_airfoils([airfoil_coords_path])
    if not airfoil_paths:
        raise FileNotFoundError(f'No airfoil .dat/.txt files found in {airfoil_coords_path}')
    mach, rn, ncrit, airfoils = space.sample(n_samples, airfoils=airfoil_paths)

    # distribute load to n cores
    mach_chunks, rn_chunks, ncrit_chunks, af_chunks = split_cases(mach, rn, ncrit, airfoils, n_cores)
    params = [
        (af, m, r, n_, polar_folder, panels, verbose)
        for af, m, r, n_ in zip(af_chunks, mach_chunks, rn_chunks, ncrit_chunks)
    ]

    # ================================== Run XFoil ==================================
    check_polar_folder(polar_folder)
    start_monitor(scan_interval_s=46, exec_path=EXEC_PATH)
    print('Watchdog armed (scan every 46s).')
    with multiprocessing.Pool(processes=len(params)) as p:
        p.starmap(partial(run_list, exec_path=EXEC_PATH), params)

    # ================================== Check Cases ==================================
    check_cases(polar_folder, np.concatenate(mach_chunks), np.concatenate(rn_chunks),
                np.concatenate(ncrit_chunks), np.concatenate(af_chunks))

    # # ================================= Process data =================================
    # extract_polar(polar_folder, airfoil_coords_path, f'Datasets/{polar_folder}.xlsx')
    return


# ============================== Grid Sweep ==============================
def grid_sweep():
    from src.sweep import sweep
    DATA_DIR = _REPO / 'examples' / 'data' / 'LRe_airfoils'
    OUT_DIR = _REPO / 'examples' / 'polar_outputs' / 'LRe_airfoils'

    # sweep axes: any of these can be a list (or a Sobol DOE via sobol_n)
    MACH = 0.25
    RE = [1e4, 5e4, 2e5]          # Reynolds number sweep
    NCRIT = 9
    PANELS = 200
    N_CORES = 3

    sweep(
        [str(DATA_DIR)],
        mach=MACH,
        re=RE,
        ncrit=NCRIT,
        panels=PANELS,
        polar_folder=str(OUT_DIR),
        n_cores=N_CORES,
        verbose=1,
        timeout=60,
        job_monitor=True,
        exec_path=EXEC_PATH,
        )

    polars = sorted(OUT_DIR.glob("M*.txt"))
    print(f"\n{len(polars)} polar(s) written to {OUT_DIR}")
    return


if __name__ == "__main__":
    main()
