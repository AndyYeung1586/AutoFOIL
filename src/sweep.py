"""AutoFOIL flexible sweep driver.

Run XFOIL over any combination of airfoils x Mach x Re x Ncrit:
airfoil sweep, mach sweep, Re sweep, ncrit sweep, or a full Sobol DOE.

Run as a library:     from src.sweep import sweep

Pass exec_path to select the XFOIL executable. Tip: run
examples/job_monitor.py alongside to kill hung processes during long
sweeps.
"""
import glob
import itertools
import multiprocessing
import os
from functools import partial

import numpy as np
from tqdm import tqdm

from .run_xfoil import run_xfoil
from .xfoil_sampler import generate_sobol_samples_with_airfoil


def expand_airfoils(airfoils):
    """Accept a list of file paths, glob patterns, and/or directories.

    Directories expand to their sorted *.dat and *.txt files. Polars are
    named after the file stem, so a directory holding both foo.dat and
    foo.txt is rejected: running both would overwrite the same polar.
    """
    paths = []
    for spec in airfoils:
        spec = str(spec)
        if os.path.isdir(spec):
            matches = sorted(glob.glob(os.path.join(spec, '*.dat'))) + \
                sorted(glob.glob(os.path.join(spec, '*.txt')))
            paths += matches
        elif any(ch in spec for ch in '*?'):
            paths += sorted(glob.glob(spec))
        else:
            paths.append(spec)

    # reject stems that would map to the same polar filename (foo.dat/foo.txt)
    by_stem = {}
    for path in paths:
        stem = os.path.normcase(os.path.splitext(os.path.basename(path))[0])
        previous = by_stem.get(stem)
        if previous is not None and os.path.abspath(previous) != os.path.abspath(path):
            raise ValueError(
                f'Duplicate airfoil name: {previous} and {path} share the stem '
                f'"{stem}" and would write the same polar file. Keep only one '
                f'of them (a .dat/.txt pair cannot coexist in a sweep).')
        by_stem[stem] = path

    return paths


def sweep(airfoils, mach=0.3, re=1e6, ncrit=9, panels=199,
          polar_folder='Polar', n_cores=1, verbose=1, timeout=45,
          sobol_n=None, seed=1984, sobol_space=None,
          job_monitor=False, monitor_timeout=46, log_folder=None, exec_path=None):
    """Run XFOIL polars over the requested sweep.

    Parameters
    ----------
    airfoils : list of str
        Airfoil coordinate files, globs, and/or directories to sweep.
    mach, re, ncrit : scalar or list
        Sweep value(s); each scalar/list defines an axis of the sweep.
        All combinations are run (cartesian product) unless a Sobol DOE is
        requested via sobol_space/sobol_n.
    panels : int
        Number of panels passed to XFOIL.
    polar_folder : str
        Directory receiving the polar files (created if missing).
    n_cores : int
        Parallel workers (multiprocessing.Pool); 1 = serial with progress bar.
    verbose : int
        Passed through to run_xfoil (4 shows the scratch dir xfoil runs in
        and the bare LOAD/PACC names it is given).
    timeout : float
        Per-case xfoil timeout in seconds.
    log_folder : str, optional
        Directory for per-case xfoil logs (default:
        ``<polar_folder>/logs``). Logs are kept only for cases that produce
        no polar at all; successful and partial runs have theirs removed.
    sobol_space : SobolSpace, optional
        Configured src.xfoil_sampler.SobolSpace replacing the
        cartesian sweep; requires sobol_n and takes precedence over the
        mach/re/ncrit/seed axes.
    sobol_n : int, optional
        Number of Sobol samples replacing the cartesian sweep (required when
        sobol_space is given; without it, the legacy campaign generator is
        used).
    seed : int
        Seed for the legacy Sobol sampler (ignored when sobol_space is given;
        a SobolSpace carries its own seed).
    job_monitor : bool
        Start the XFOIL watchdog in a daemon thread for the duration of the
        sweep - kills processes older than 180 s.
    monitor_timeout : float
        Watchdog scan interval in seconds.
    exec_path : str or Path, optional
        XFOIL executable to run. Defaults to the package's bin/xfoil.exe.

    Returns
    -------
    list of (airfoil_path, mach, re, ncrit) cases that were run.
    """
    airfoil_paths = expand_airfoils(airfoils)
    if not airfoil_paths:
        raise ValueError(f'No airfoil files found for: {airfoils}')

    mach_list = np.atleast_1d(mach).tolist()
    re_list = np.atleast_1d(re).tolist()
    ncrit_list = np.atleast_1d(ncrit).tolist()

    if sobol_space is not None:
        if sobol_n is None:
            raise ValueError('sobol_space requires sobol_n (number of samples).')
        m, rn, nc, af = sobol_space.sample(sobol_n, airfoils=airfoil_paths)
        cases = list(zip(af, m, rn, nc))
    elif sobol_n is not None:
        m, rn, nc, af = generate_sobol_samples_with_airfoil(
            sobol_n, airfoil_paths, seed=seed)
        cases = list(zip(af, m, rn, nc))
    else:
        cases = list(itertools.product(airfoil_paths, mach_list, re_list, ncrit_list))

    os.makedirs(polar_folder, exist_ok=True)
    print(f'AutoFOIL sweep: {len(cases)} cases, {len(airfoil_paths)} airfoils -> {polar_folder}/')

    if job_monitor:
        from .xfoil_job_monitor import start_monitor
        start_monitor(scan_interval_s=monitor_timeout, exec_path=exec_path)
        print(f'Watchdog armed (scan every {monitor_timeout:.0f}s).')

    args = [(ap, m, r, n, polar_folder, panels, verbose, timeout, log_folder)
            for ap, m, r, n in cases]
    runner = partial(run_xfoil, exec_path=exec_path)

    if n_cores > 1:
        with multiprocessing.Pool(processes=n_cores) as p:
            p.starmap(runner, args)
    else:
        for case_args in tqdm(args, disable=verbose == 0):
            runner(*case_args)

    return cases
