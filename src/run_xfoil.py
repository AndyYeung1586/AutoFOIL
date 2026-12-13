# ================================================================
# AutoFOIL canonical XFOIL driver (formerly Transition_Full_Range/xfoil_run.py)
# ================================================================
# Andy Yeung 08/06/2026
# RUN xfoil_job_monitor.py when using this script

import glob
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import fit_spline as fs  # in-package CST module
from ._paths import BIN_DIR

# Default executable for backward compatibility. Entry points (run_polar,
# sweep, examples) pass exec_path explicitly to select a native binary.
DEFAULT_EXEC_PATH = str(BIN_DIR / "xfoil.exe")

# xfoil only ever sees bare filenames inside its own scratch directory:
# it cannot handle spaces and mangles filenames longer than 63 characters
# (see _paths.MAX_XFOIL_NAME). Keeping every name short and local makes the
# driver independent of where it was launched from and of how deep/spacey
# the workspace path is.
XFOIL_SCRIPT = 'xfoil.in'
XFOIL_AIRFOIL = 'airfoil.dat'
XFOIL_POLAR = 'polar.txt'

# requested polar range and interpolation tolerance
ALFA_MIN = -10.0
ALFA_MAX = 20.0
ALFA_COMPLETE_TOL = 2.0


# declare a dataclass to pass xfoil parameters easier
@dataclass
class XFoilConfig:
    airfoil_path: str
    mach: float
    re: float
    ncrit: float
    panels: int
    ifile: str
    ofile: str
    scratch_dir: str
    logfile: str
    start_alfa: float
    end_alfa: float
    alfa_step: float
    panel_recon: bool
    tripped: bool
    verbose: int
    timeout: int
    exec_path: str
    # number of xfoil calls made for this case (keys the dump filenames)
    run_index: int = 0
    # alfa -> dump file of the last call that actually converged that alfa
    # (a failed call still executes its dump commands, which would leave
    # the previous point's BL state behind, so dumps are only trusted when
    # their alfa appended a polar row during the very same call)
    dump_manifest: dict = field(default_factory=dict)
    # per-CASE wall-clock budget [s]: when set, the retry ladder aborts once
    # elapsed exceeds it and each xfoil call is capped by the remaining time
    budget_s: float = 90.0       # hard per-case cap [s]; None = unlimited
    t_start: float = 0.0


def get_airfoil_name(airfoil_path):
    return airfoil_path.split('\\')[-1].split('/')[-1].split('.')[0]


def split_cases(mach, rn, ncrit, airfoils, n_sublist):
    # deterministic, load-balanced chunking (no shuffle → reproducible)
    n_cases = len(mach)
    sublist_size = n_cases // n_sublist
    if sublist_size == 0:
        raise ValueError('n_sublist is larger than the number of cases!')
    sublist_remainder = n_cases % n_sublist

    start = 0
    mach_sublist, rn_sublist, ncrit_sublist, airfoil_sublist = [], [], [], []
    for i in range(n_sublist):
        if sublist_remainder >= 1:
            end = start + sublist_size + 1
            sublist_remainder -= 1
        else:
            end = start + sublist_size
        mach_sublist.append(mach[start:end])
        rn_sublist.append(rn[start:end])
        ncrit_sublist.append(ncrit[start:end])
        airfoil_sublist.append(airfoils[start:end])
        start = end
    return mach_sublist, rn_sublist, ncrit_sublist, airfoil_sublist


def check_polar_folder(polar_folder):
    os.makedirs(polar_folder, exist_ok=True)
    return


# ====================================================================================
# ==================================  running xfoil  =================================
# ====================================================================================
def run_list(airfoil_paths, mach_list, rn_list, ncrit_list, polar_folder='Polar', panels=199, verbose=1,
             timeout=45, exec_path=None):
    for (airfoil_path, mach, rn, ncrit) in zip(airfoil_paths, mach_list, rn_list, ncrit_list):
        # mach = mach_list[i].astype(float)
        # rn = rn_list[i].astype(float)
        # ncrit = ncrit_list[i].astype(float)
        # airfoil_path = airfoil_paths[i]
        run_xfoil(airfoil_path, mach, rn, ncrit, polar_folder, panels, verbose, timeout,
                  exec_path=exec_path)
    return


def polar_tag(mach, rn, ncrit):
    """XFOIL-notation tags for filenames; dots replaced by underscores.

    Re uses XFOIL's scientific form (X.XXXe+XX -> X_XXXe+XX);
    Mach/Ncrit use three decimals (0.XXX / X.XXX -> 0_XXX / X_XXX).
    Tag groups are joined by '-' so dashes in airfoil names stay safe.
    """
    m_tag = f'{float(mach):.3f}'.replace('.', '_')
    re_tag = f'{float(rn):.3e}'.replace('.', '_')
    n_tag = f'{float(ncrit):.3f}'.replace('.', '_')
    return f'M{m_tag}-Re{re_tag}-N{n_tag}'


def polar_filename(polar_folder, mach, rn, ncrit, airfoil_name):
    """Final polar filename, e.g. M0_150-Re2_000e+05-N9_000-pareto_airfoil_1.txt"""
    return os.path.join(polar_folder, f'{polar_tag(mach, rn, ncrit)}-{airfoil_name}.txt')


def run_xfoil(airfoil_path, mach, rn, ncrit, polar_folder='Polar', panels=199, verbose=1, timeout=45,
              log_folder=None, alfa_min=None, alfa_max=None, budget_s=90.0, exec_path=None):
    # initialize variables
    airfoil = get_airfoil_name(airfoil_path)
    exec_path = str(Path(exec_path or DEFAULT_EXEC_PATH).expanduser().resolve())

    # requested polar range (module constants keep the historical behavior
    # for callers that do not pass a range explicitly)
    if alfa_min is None:
        alfa_min = ALFA_MIN
    if alfa_max is None:
        alfa_max = ALFA_MAX

    def _polar_complete(ofile):
        return polar_complete(ofile, ALFA_COMPLETE_TOL, alfa_min, alfa_max)

    # Resolve everything up front: Python-side IO is absolute, so the driver
    # behaves the same no matter which directory it was launched from.
    airfoil_path = str(Path(airfoil_path).expanduser().resolve())
    polar_folder = str(Path(polar_folder).expanduser().resolve())
    if not os.path.isfile(airfoil_path):
        raise FileNotFoundError(f'Airfoil coordinate file not found: {airfoil_path}')
    check_polar_folder(polar_folder)

    # XFOIL logs go to their own folder so polar output stays clean (and
    # extract_polar() never has to skip non-polar files). The log is written
    # directly, so it survives a timeout / hard kill; successful cases have
    # their log removed again on the way out.
    log_folder = str(Path(log_folder or os.path.join(polar_folder, 'logs')).expanduser().resolve())
    os.makedirs(log_folder, exist_ok=True)

    final_polar = polar_filename(polar_folder, mach, rn, ncrit, airfoil)
    partial_polar = final_polar.replace('.txt', '-partial.txt')
    final_log = os.path.join(log_folder,
                             os.path.splitext(os.path.basename(final_polar))[0] + '.log')

    # Every case gets a private scratch directory inside polar_folder. xfoil
    # is started with cwd=scratch and only sees bare filenames (airfoil.dat
    # and polar.txt), which sidesteps its 63-character / no-spaces filename
    # limits entirely. Being inside polar_folder also means the polar can be
    # moved out atomically (same volume).
    scratch_dir = tempfile.mkdtemp(prefix='.xfoil_', dir=polar_folder)

    # create a config dataclass for each airfoil
    xfoil_cfg = XFoilConfig(
        airfoil_path=airfoil_path,
        mach=mach,
        re=rn,
        ncrit=ncrit,
        panels=panels,
        ifile=os.path.join(scratch_dir, XFOIL_SCRIPT),
        ofile=os.path.join(scratch_dir, XFOIL_POLAR),
        scratch_dir=scratch_dir,
        logfile=final_log,
        start_alfa=0,
        end_alfa=alfa_max,
        alfa_step=0.2,
        panel_recon=True,
        tripped=False,
        verbose=verbose,
        timeout=timeout,
        exec_path=exec_path,
        budget_s=budget_s,
        t_start=time.monotonic(),
    )

    # ==================== First Pass ====================
    vprint(verbose, 2, f'Running {airfoil}')

    try:
        # snapshot the airfoil under a short, space-free local name
        shutil.copyfile(airfoil_path, os.path.join(scratch_dir, XFOIL_AIRFOIL))

        # call xfoil to run full polar based on the config params
        if not _polar_complete(xfoil_cfg.ofile):
            sweep_both_directions(xfoil_cfg, 0.2, alfa_min=alfa_min, alfa_max=alfa_max)

        # ==================== panel number sweep ====================
        def run_case():
            for n_panels in [160]:
                for alfa_step in [0.2, 0.1]:
                    # check previous polar file for completion
                    if _polar_complete(xfoil_cfg.ofile):
                        vprint(verbose, 1, f'Polar complete for {airfoil} | mach {mach:.3f} | Rn {rn:.3e} | Ncrit {ncrit:>2.3f}')
                        return 1

                    # remove old polar file
                    if os.path.exists(xfoil_cfg.ofile):
                        vprint(verbose, 2, 'Removing old polar file ...')
                        os.remove(xfoil_cfg.ofile)

                    # stale BL dumps are void too: delta-star depends on
                    # paneling, and this retry re-solves every point with
                    # the new panel number
                    xfoil_cfg.dump_manifest.clear()
                    for dump_file in glob.glob(os.path.join(scratch_dir, 'd*.txt')):
                        try:
                            os.remove(dump_file)
                        except OSError:
                            pass  # best effort: the manifest isfile check
                                  # skips a dump that could not be removed

                    # rerun xfoil with new config params
                    vprint(verbose, 2, f'Running {airfoil} with {n_panels} panels ...')
                    new_panel_cfg = replace(xfoil_cfg, panels=n_panels, panel_recon=True)
                    sweep_both_directions(new_panel_cfg, alfa_step, alfa_min=alfa_min, alfa_max=alfa_max)

            return 0
        case_done = run_case()
        if not case_done and _polar_complete(xfoil_cfg.ofile):
            case_done = 1
            vprint(verbose, 1, f'Polar complete for {airfoil} | mach {mach:.3f} | Rn {rn:.3e} | Ncrit {ncrit:>2.3f}')

        if not case_done:
            vprint(verbose, 1, f'\tFull Polar unavailable for {airfoil} | mach {mach:.3f} | Rn {rn:.3e} | Ncrit {ncrit:>2.3f}')
            vprint(verbose, 1, f'\tPartial polar kept as {partial_polar}')

    finally:
        # move the scratch polar to the descriptive name (or -partial).
        # Logs live in log_folder: keep them only when no polar at all was
        # produced, since those are the runs worth diagnosing.
        log_to_print = None
        cleanup = True
        try:
            if os.path.exists(xfoil_cfg.ofile):
                if _polar_complete(xfoil_cfg.ofile):
                    os.replace(xfoil_cfg.ofile, final_polar)
                    polar_target = final_polar
                else:
                    os.replace(xfoil_cfg.ofile, partial_polar)
                    polar_target = partial_polar
                # complete or partial polar: drop the successful run log
                try:
                    os.remove(xfoil_cfg.logfile)
                except OSError:
                    pass
                # reduce the per-alpha BL dumps to the trailing-edge
                # delta-star sidecar while the scratch dir still holds them
                try:
                    write_bl_sidecar(xfoil_cfg.scratch_dir, polar_target,
                                     xfoil_cfg.dump_manifest)
                except (OSError, ValueError) as exc:
                    print(f'**** could not write BL sidecar for {polar_target}: {exc} ****')
            elif os.path.exists(xfoil_cfg.logfile):
                log_to_print = xfoil_cfg.logfile
            else:
                vprint(verbose, 1, f'=== XFOIL Failed Catastrophically ===    {airfoil} | mach {mach:.3f} | Rn {rn:.3e} | Ncrit {ncrit:>2.3f}')
        except OSError as exc:
            # keep the scratch dir so the data can be recovered by hand
            cleanup = False
            print(f'**** could not move XFOIL output out of {scratch_dir}: {exc} ****')
        finally:
            if cleanup:
                shutil.rmtree(scratch_dir, ignore_errors=True)

        if log_to_print:
            print_xfoil_log(log_to_print, n_lines=None if verbose >= 4 else 12)
    return


def vprint(verbose, level, message):
    if verbose >= level:
        print(message)
    return


def print_xfoil_log(logfile, n_lines=None):
    """Print an XFOIL run log (contains XFOIL's own error messages).

    Only called when a run failed, so the logs are short; print the whole
    file unless n_lines is given.
    """
    try:
        with open(logfile, 'r') as f:
            lines = f.readlines()
    except (FileNotFoundError, OSError):
        print(f'(no xfoil log at {logfile})')
        return
    if n_lines is None:
        print(f'--- {logfile} ({len(lines)} lines) ---')
        shown = lines
    else:
        print(f'--- last {min(n_lines, len(lines))} lines of {logfile} ---')
        shown = lines[-n_lines:]
    for line in shown:
        print('    ' + line.rstrip())
    return


def alfa_sequence(start_alfa, end_alfa, alfa_step):
    """Inclusive alpha list matching XFOIL's ASEQ start-end-step sweep.

    ceil() keeps fractional-grid starts (the 0.1-offset fallback seeds) from
    stopping one step short of the target angle; the overshoot stays below
    one step, which polar_complete's interpolation tolerance absorbs. Values
    are rounded to 2 decimals so the list lands exactly on the grid the
    polar file reports and the BL dump filenames key on.
    """
    n_steps = math.ceil(abs(end_alfa - start_alfa) / abs(alfa_step))
    return [round(start_alfa + i * alfa_step, 2) for i in range(n_steps + 1)]


def dump_name(alfa, run_index):
    """Bare scratch filename of one operating point's XFOIL BL dump.

    Keyed by the calling xfoil run (3 digits) and alpha in tenths (the sweep
    grid is always a multiple of 0.1); 'm' replaces the minus sign so names
    stay dot- and dash-free for XFOIL, e.g. d000a20.txt / d003m100.txt.
    Per-run names keep a failed run from overwriting a valid dump of an
    earlier run (the sidecar writer picks via the dump manifest).
    """
    index = int(round(alfa * 10))
    tenths = f'm{abs(index)}' if index < 0 else f'a{index}'
    return f'd{run_index % 1000:03d}{tenths}.txt'


def write_xfoil_script(cfg: XFoilConfig, alfas):
    """
    write the complete xfoil script for one sweep call

    The sweep block is one ALFA/DUMP pair per operating point instead of a
    single ASEQ line: every converged point drops its boundary-layer dump
    (the source of the trailing-edge delta-star sidecar) at no extra solver
    cost, because successive ALFA commands run the same warm-started
    sequence ASEQ does.

    All filenames are bare names resolved against xfoil's working directory
    (the per-case scratch dir), so they are short and space-free by design.

    :param cfg: xfoil run configuration
    :param alfas: angle-of-attack list this call should cover
    :return:
    """
    lines = [
        'plop\n',                                    # toggle plotting option
        'g f\n', '\n',                               # turn off graphics, exit menu
        f'load {XFOIL_AIRFOIL}\n', '\n',             # load airfoil coords, exit menu
    ]
    if cfg.panel_recon:
        lines += ['pane\n', 'ppar\n', f'n {cfg.panels}\n', '\n', '\n']
    else:
        lines += ['\n'] * 5                          # keep the template spacing

    lines += [
        'oper\n',                                    # operation menu
        f'm {cfg.mach}\n',                           # set mach number
        # the Reynolds number is written in X.XXXe+06 form (the polar dump
        # machinery always emits it that way, so the script matches it)
        f'visc {cfg.re * 0.000001:.3f}e+06\n',       # viscous mode and Rn
        'vpar\n',                                    # toggle bl parameters menu
        'xtr 0 0\n' if cfg.tripped else f'N {cfg.ncrit}\n',   # trip / NCrit
        '\n',                                        # exit vpar menu
        'pacc\n',                                    # point accumulator
        f'{XFOIL_POLAR}\n',                          # save polar file
        '\n',                                        # no PACC dump file (binary)
    ]
    for alfa in alfas:
        # the "!" after each ALFA answers XFOIL's interactive
        # "CPCALC: Local speed too large ... Type "!" to continue iterating"
        # prompt when the Karman-Tsien correction trips at negative alpha on
        # thin plates; at top level it is ignored, so it is harmless when the
        # point converges normally (without it the prompt consumes the next
        # script line / EOF-aborts the call)
        lines += [f'alfa {alfa:g}\n', '!\n', f'dump {dump_name(alfa, cfg.run_index)}\n']
    lines += ['\n', 'quit\n']                        # exit oper menu, quit

    with open(cfg.ifile, 'w') as file:
        file.writelines(lines)
    return


def run_sweep(cfg: XFoilConfig, start_alfa, end_alfa, alfa_step, initial_sweep=False):
    cfg.start_alfa, cfg.end_alfa, cfg.alfa_step = start_alfa, end_alfa, alfa_step
    target_end = end_alfa
    remaining = _budget_remaining(cfg)
    if remaining is not None and remaining <= 1.0:
        print(f'**** {cfg.airfoil_path} case budget exhausted (sweep aborted) ****')
        return False

    repeat, previous_check, previous_check2 = 0, None, None
    while True:
        vprint(cfg.verbose, 3, 'Calling XFoil ... ')
        call_xfoil(cfg)
        last_alfa = nearest_alfa(cfg.ofile, target_end)
        if last_alfa is None:
            vprint(cfg.verbose, 1, f'*** XFOIL produced no polar for {cfg.airfoil_path} ***')
            if not initial_sweep:
                print_xfoil_log(cfg.logfile, n_lines=None if cfg.verbose >= 4 else 12)
            return False
        vprint(cfg.verbose, 3, f'Last converged angle: {last_alfa}')

        # give-up detector: the solver diverged at the same AoA, OR the
        # restart angle OSCILLATES between two values (A -> B -> A), which
        # the exact-repeat test alone lets run forever
        if last_alfa == previous_check or last_alfa == previous_check2:
            vprint(cfg.verbose, 3, 'Repeated!')
            repeat += 1
        else:
            repeat = 0
        previous_check2 = previous_check
        previous_check = last_alfa

        # this check if too much cases have failed
        if (repeat + 1) * abs(cfg.alfa_step) > ALFA_COMPLETE_TOL:
            vprint(cfg.verbose, 2, f'FAILED TO COMPLETE SWEEP FOR {cfg.airfoil_path}!')
            return False

        # this determines if the run is complete or AoAs need to be adjusted
        if abs(last_alfa) >= abs(target_end):
            vprint(cfg.verbose, 3, 'RUN COMPLETED!')
            return True

        # initial_sweep performs exactly one sweep call from a candidate start.
        if initial_sweep:
            return False

        cfg.start_alfa = round(last_alfa + (repeat + 1) * cfg.alfa_step, 2)
        cfg.end_alfa = round(target_end + (repeat + 1) * cfg.alfa_step, 2)
        vprint(cfg.verbose, 3, f'RERUNNING ... now restart angle: {cfg.start_alfa} to {cfg.end_alfa}')


def _budget_remaining(cfg) -> float:
    """Remaining wall-clock budget [s] for this case, or None (unlimited)."""
    if cfg.budget_s is None:
        return None
    return cfg.budget_s - (time.monotonic() - cfg.t_start)


def call_xfoil(cfg: XFoilConfig):
    """
    given simulation parameters, write the xfoil script and call the configured
    XFOIL executable

    xfoil runs with cwd=scratch_dir and only bare filenames in the script, so
    long / space-containing workspace paths never reach its command parser.
    """
    # regenerate the whole script each call: it now carries one ALFA/DUMP
    # pair per operating point of the requested sweep range
    cfg.run_index += 1
    alfas = alfa_sequence(cfg.start_alfa, cfg.end_alfa, cfg.alfa_step)
    write_xfoil_script(cfg, alfas)
    vprint(cfg.verbose, 4, f'  LOAD: {XFOIL_AIRFOIL} (cwd={cfg.scratch_dir})')
    vprint(cfg.verbose, 4, f'  PACC: {XFOIL_POLAR}')
    if alfas:
        vprint(cfg.verbose, 4,
               f'  ALFA/DUMP: {len(alfas)} points '
               f'({dump_name(alfas[0], cfg.run_index)} .. {dump_name(alfas[-1], cfg.run_index)})')

    # snapshot the polar accumulation so the freshly dumped operating points
    # can be identified afterwards: PACC appends a row only when a point
    # converges, so any alfa whose row count grows during this call owns a
    # dump written from its own converged solution (a failed alfa would
    # otherwise dump the previous point's BL state)
    rows_before = Counter(round(alfa, 3) for alfa in read_polar_alphas(cfg.ofile))

    # call xfoil (mute xfoil terminal output, keep a log for diagnosis).
    # No shell: a timeout then kills xfoil itself instead of a shell wrapper,
    # and no path ever has to survive shell quoting.
    logfile = cfg.logfile
    call_timeout = cfg.timeout
    remaining = _budget_remaining(cfg)
    if remaining is not None:
        call_timeout = min(call_timeout, max(remaining, 1.0))
        if remaining <= 1.0:
            print(f'**** {cfg.airfoil_path} case budget exhausted '
                  f'(call skipped) ****')
            return
    try:
        with open(cfg.ifile, 'r') as stdin, open(logfile, 'w') as stdout:
            ret = subprocess.run([cfg.exec_path], stdin=stdin, stdout=stdout,
                                 stderr=subprocess.STDOUT,
                                 cwd=cfg.scratch_dir, timeout=call_timeout)
        if ret.returncode != 0:
            print(f'**** XFOIL exited with code {ret.returncode} for {cfg.airfoil_path} (see {logfile}) ****')
    except subprocess.TimeoutExpired:
        print(f'**** {cfg.airfoil_path} Timed Out! (see {logfile}) ****')

    rows_after = Counter(round(alfa, 3) for alfa in read_polar_alphas(cfg.ofile))
    for alfa in alfas:
        key = round(alfa, 3)
        if rows_after[key] > rows_before[key]:
            cfg.dump_manifest[key] = os.path.join(cfg.scratch_dir,
                                                  dump_name(alfa, cfg.run_index))

    return


def read_polar_alphas(ofile):
    """Return converged alpha values from an XFOIL polar file.

    Missing files, header-only files, and repeated PACC header lines all
    yield an empty list or are skipped without raising.
    """
    try:
        with open(ofile, 'r') as file:
            lines = file.readlines()[12:]  # Skip to the polar table
    except (FileNotFoundError, OSError):
        return []

    alphas = []
    for line in lines:
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            alphas.append(float(fields[0]))
        except ValueError:
            continue
    return alphas


def nearest_alfa(ofile, intended_alfa):
    """Converged alpha closest to intended_alfa, or None if there is no data.

    On an exact tie (e.g. -9.9 and -10.1 around -10), prefer the alpha with
    the larger magnitude so a sweep that overshoots its endpoint still counts
    as complete.
    """
    alphas = read_polar_alphas(ofile)
    if not alphas:
        return None
    return min(alphas, key=lambda alfa: (abs(intended_alfa - alfa), -abs(alfa)))


def polar_side_alphas(ofile):
    """Return (positive_alphas, negative_alphas)."""
    alphas = read_polar_alphas(ofile)
    return ([alfa for alfa in alphas if alfa > 0],
            [alfa for alfa in alphas if alfa < 0])


def dedupe_polar(ofile):
    """Sort polar data rows by alpha and keep one row per alpha."""
    try:
        with open(ofile, 'r') as file:
            lines = file.readlines()
    except OSError:
        return

    if len(lines) <= 12:
        return

    header = lines[:12]
    rows = {}
    for line in lines[12:]:
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            alfa = float(fields[0])
        except ValueError:
            continue
        rows[round(alfa, 4)] = line.rstrip()

    try:
        with open(ofile, 'w') as file:
            file.writelines(header)
            for alfa in sorted(rows):
                file.write(rows[alfa] + '\n')
    except OSError:
        pass


def fallback_candidates(fallback_step, fallback_range, side):
    """Candidate starting alphas for the missing-side fallback.

    Candidates are offset by half a step so an ALFA sweep from them does
    not land exactly on 0 deg, which is often the nonconverging point.
    """
    count = max(1, int(fallback_range / fallback_step))
    offsets = [round((index + 0.5) * fallback_step, 3)
               for index in range(count)]

    if side == 'negative':
        return [value for pair in zip(offsets, [-offset for offset in offsets])
                for value in pair]
    return [value for pair in zip([-offset for offset in offsets], offsets)
            for value in pair]


def find_fallback_alfa(cfg, side, end_alfa, alfa_step,
                       fallback_step, fallback_range):
    """Try fallback starting alphas until the missing side gains data."""
    direction = 1 if end_alfa > 0 else -1
    sweep_step = direction * abs(alfa_step)

    for offset in fallback_candidates(fallback_step, fallback_range, side):
        vprint(cfg.verbose, 3, f'Fallback attempt at alpha {offset:+.2f} ({side})')
        before = len(read_polar_alphas(cfg.ofile))
        run_sweep(cfg, offset, end_alfa, sweep_step, initial_sweep=True)
        alphas = read_polar_alphas(cfg.ofile)
        new_rows = alphas[before:] if len(alphas) >= before else alphas
        new_side = [
            alfa for alfa in new_rows
            if (alfa > 0 if side == 'positive' else alfa < 0)
        ]

        if new_side:
            # Closest-to-zero seed gives the follow-up sweep the best chance
            # of closing the gap toward the opposite side.
            return min(new_side, key=abs)

    return None


def complete_missing_side(cfg, side, end_alfa, alfa_step, tolerance,
                          alfa_min=None, alfa_max=None):
    """Try to initialize a missing positive/negative side of the polar."""
    if polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max):
        return True

    pos, neg = polar_side_alphas(cfg.ofile)
    current = pos if side == 'positive' else neg

    # The side already has data. This is a stall/gap problem, not a
    # failure to initialize, so the normal sweep/panel retry handles it.
    if current:
        return False

    opposite = neg if side == 'positive' else pos
    direction = 1 if end_alfa > 0 else -1
    sweep_step = direction * abs(alfa_step)

    # Cheap attempt: seed from the closest converged point on the other side.
    if opposite:
        seed = min(opposite, key=abs)
        vprint(cfg.verbose, 2,
               f'{side} side missing; trying opposite seed {seed:+.1f}')
        run_sweep(cfg, seed, end_alfa, sweep_step)

        if polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max):
            return True

    # Bounded fallback scan within the interpolation window.
    seed = find_fallback_alfa(
        cfg, side, end_alfa,
        alfa_step=alfa_step,
        fallback_step=alfa_step,
        fallback_range=tolerance,
    )

    if seed is None:
        return polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max)

    vprint(cfg.verbose, 2,
           f'{side} fallback seed found at {seed:+.1f}; completing sweep')

    if not polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max):
        run_sweep(cfg, seed, end_alfa, sweep_step)

    return polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max)


def sweep_both_directions(cfg, alfa_step, tolerance=ALFA_COMPLETE_TOL,
                          alfa_min=None, alfa_max=None):
    """Run both AoA directions, then repair a missing side within tolerance."""
    if alfa_min is None:
        alfa_min = ALFA_MIN
    if alfa_max is None:
        alfa_max = ALFA_MAX
    run_sweep(cfg, 0, alfa_max, alfa_step)
    run_sweep(cfg, 0, alfa_min, -alfa_step)

    if not polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max):
        complete_missing_side(cfg, 'positive', alfa_max, alfa_step, tolerance,
                              alfa_min=alfa_min, alfa_max=alfa_max)
        complete_missing_side(cfg, 'negative', alfa_min, alfa_step, tolerance,
                              alfa_min=alfa_min, alfa_max=alfa_max)

    dedupe_polar(cfg.ofile)
    return polar_complete(cfg.ofile, tolerance, alfa_min, alfa_max)


def find_missing_alfa(ofile, alfa_min=None, alfa_max=None):
    """
    given polar output file, report any missing angle between [alfa_min, alfa_max]
    :param ofile: polar output name
    :return: a set of missing angles
    """
    if alfa_min is None:
        alfa_min = ALFA_MIN
    if alfa_max is None:
        alfa_max = ALFA_MAX
    expected_alfas = set(range(int(alfa_min), int(alfa_max) + 1))
    alphas = read_polar_alphas(ofile)
    found_alfas = {int(alfa) for alfa in alphas if alfa == int(alfa)}
    return expected_alfas - found_alfas


def polar_complete(ofile, tolerance, alfa_min=None, alfa_max=None):
    if alfa_min is None:
        alfa_min = ALFA_MIN
    if alfa_max is None:
        alfa_max = ALFA_MAX
    alphas = sorted(read_polar_alphas(ofile))
    if not alphas:
        return False

    expected_alfas = set(range(int(alfa_min), int(alfa_max) + 1))
    found_alfas = {int(alfa) for alfa in alphas if alfa == int(alfa)}
    missing_alfas = expected_alfas - found_alfas

    for missing_alfa in missing_alfas:
        lower_check = max((alfa for alfa in alphas if alfa < missing_alfa), default=None)
        upper_check = min((alfa for alfa in alphas if alfa > missing_alfa), default=None)

        # check if the margin is small enough that linear interpolation make sense
        if lower_check is None or upper_check is None:
            return False
        if upper_check - lower_check > tolerance:
            return False

    return True


# ====================================================================================
# ================  bl dump sidecar (trailing-edge delta-star)  ======================
# ====================================================================================
def bl_sidecar_path(polar_path):
    """Sidecar filename holding the TE delta-star values of one polar."""
    return os.path.splitext(polar_path)[0] + '_bl.txt'


def airfoil_te_x(airfoil_file):
    """Trailing-edge x of an airfoil coordinate file (largest x), or None."""
    te_x = None
    try:
        with open(airfoil_file, 'r') as file:
            for line in file:
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    x = float(parts[0])
                except ValueError:
                    continue  # header line
                te_x = x if te_x is None else max(te_x, x)
    except OSError:
        return None
    return te_x


def dump_te_dstar(dump_file, te_x):
    """Trailing-edge delta-star of both surfaces from one XFOIL BL dump.

    The dump holds one row per BL/wake station (s, x, y, Ue/Vinf, Dstar,
    Theta, Cf, H). Side 1 (upper surface) starts at the trailing edge
    (s = 0), side 2 runs from the leading edge to the trailing edge and
    then continues into the wake, where x grows past the airfoil's TE x
    and Cf vanishes. Hence:

    - upper TE: the first data row
    - lower TE: the last row still on the surface (x <= te_x), which
      skips the wake rows that trail it

    Returns (dstar_te_upper, dstar_te_lower); entries are None when the
    dump is empty or malformed.
    """
    dstar_upper, dstar_lower = None, None
    with open(dump_file, 'r') as file:
        for line in file:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                x, dstar = float(parts[1]), float(parts[4])
            except ValueError:
                continue  # header / malformed row
            if dstar_upper is None:
                dstar_upper = dstar
            if x <= te_x + 1e-6:
                dstar_lower = dstar
    return dstar_upper, dstar_lower


def write_bl_sidecar(scratch_dir, polar_path, dump_manifest, airfoil_file=None):
    """Write the trailing-edge delta-star sidecar for one polar file.

    For every converged alpha in the polar, the BL dump of the last xfoil
    call that actually converged that alpha (see the dump manifest built by
    call_xfoil) is parsed and the values are saved as plain text next to
    the polar:

        #      alfa    dstar_te_upper    dstar_te_lower

    Alphas without a manifest entry (never converged, or their dump could
    not be kept) simply get no sidecar row.

    :param scratch_dir: directory holding airfoil.dat and the d*.txt dumps
    :param polar_path: final (or partial) polar the sidecar belongs to
    :param dump_manifest: {alfa: dump file path} as built by call_xfoil
    :param airfoil_file: coordinate file for the TE x lookup (defaults to
                         the scratch copy)
    :return: the sidecar path, or None when no dump produced data
    """
    airfoil_file = airfoil_file or os.path.join(scratch_dir, XFOIL_AIRFOIL)
    te_x = airfoil_te_x(airfoil_file)
    if te_x is None:
        raise ValueError(f'no airfoil coordinates found in {airfoil_file}')

    rows = []
    for alfa in sorted(set(read_polar_alphas(polar_path))):
        dump_file = dump_manifest.get(round(alfa, 3))
        if dump_file is None or not os.path.isfile(dump_file):
            continue
        dstar_upper, dstar_lower = dump_te_dstar(dump_file, te_x)
        if dstar_upper is None or dstar_lower is None:
            continue
        rows.append((alfa, dstar_upper, dstar_lower))

    if not rows:
        return None

    sidecar = bl_sidecar_path(polar_path)
    with open(sidecar, 'w') as file:
        file.write(f'# AutoFOIL trailing-edge displacement thickness for: '
                   f'{os.path.basename(polar_path)}\n')
        file.write('# dstar_te_upper: first BL dump row (upper surface TE, s = 0)\n')
        file.write('# dstar_te_lower: last BL dump row on the surface (x <= TE x),'
                   ' wake rows skipped\n')
        file.write('#      alfa    dstar_te_upper    dstar_te_lower\n')
        for alfa, dstar_upper, dstar_lower in rows:
            file.write(f'{alfa:10.3f}  {dstar_upper:.6f}  {dstar_lower:.6f}\n')
    return sidecar


def read_bl_sidecar(sidecar_path):
    """Parse a TE delta-star sidecar into {alfa: (dstar_upper, dstar_lower)}."""
    values = {}
    try:
        with open(sidecar_path, 'r') as file:
            for line in file:
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    alfa, dstar_upper, dstar_lower = map(float, parts[:3])
                except ValueError:
                    continue  # comment / header row
                values[round(alfa, 3)] = (dstar_upper, dstar_lower)
    except (FileNotFoundError, OSError):
        return {}
    return values


def interpolate_bl(bl_map, target_alfa, upper_alfa, lower_alfa):
    """Linear TE delta-star interpolation between two converged alfas.

    Mirrors interpolate_data(); either side missing from bl_map yields NaN.
    """
    upper = bl_map.get(round(upper_alfa, 3))
    lower = bl_map.get(round(lower_alfa, 3))
    if upper is None or lower is None or upper_alfa == lower_alfa:
        return float('nan'), float('nan')
    coeff = (target_alfa - lower_alfa) / (upper_alfa - lower_alfa)
    return (lower[0] + (upper[0] - lower[0]) * coeff,
            lower[1] + (upper[1] - lower[1]) * coeff)


# ====================================================================================
# ======================  extracting xfoil polar (vectorized)  =======================
# ====================================================================================
def find_airfoil_coords(airfoil_coords_path, airfoil_name, airfoil_suffix='.dat'):
    """Path of an airfoil coordinate file, accepting .dat and .txt inputs.

    The requested suffix is tried first (so callers can pin an extension),
    then the other of the two extensions. Raises a clear error instead of
    letting pandas fail deep inside fit_spline.
    """
    suffixes = list(dict.fromkeys([airfoil_suffix, '.dat', '.txt']))
    for suffix in suffixes:
        candidate = os.path.join(airfoil_coords_path, f'{airfoil_name}{suffix}')
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f'No coordinate file for "{airfoil_name}" in {airfoil_coords_path} '
        f'(tried {", ".join(suffixes)}).')


def extract_polar(polar_folder, airfoil_coords_path, excel_path, airfoil_suffix='.dat', deg=8,
                  alfa_min=None, alfa_max=None):
    # input file parameters
    if alfa_min is None:
        alfa_min = ALFA_MIN
    if alfa_max is None:
        alfa_max = ALFA_MAX
    recovered = 0
    no_sidecar = []
    rows = []
    polar_files = sorted(p for p in glob.glob(f'{polar_folder}/*') if os.path.isfile(p))

    # filename pattern: M0_150-Re2_000e+05-N9_000-<airfoil>.txt (partials skipped)
    pattern = r".*M([\d_]+)-Re([\d_+eE]+)-N([\d_]+)-(.+)\.txt"
    column_name = [f'a{j}' for j in range(1, 2 * (deg + 1) + 2)]
    columns = ['airfoil name', 'mach', 'rn', 'ncrit'] + column_name

    # extract all info for each airfoil
    for ofile in tqdm(polar_files, desc='Extracting polars'):
        # read the parameters from the file name
        match = re.match(pattern, ofile)
        if match is None:
            print(f'Skipping unrecognized file: {ofile}')
            continue
        mach, rn, ncrit, airfoil_name = match.groups()
        if airfoil_name.endswith('-partial'):
            continue  # incomplete polar - never enters datasets
        if airfoil_name.endswith('_bl'):
            continue  # TE delta-star sidecar, not a polar
        mach = float(mach.replace('_', '.'))
        rn = float(rn.replace('_', '.'))
        ncrit = float(ncrit.replace('_', '.'))

        try:
            with open(ofile, 'r') as file:
                lines = file.readlines()[12:]  # Skip to the polar table
        except (FileNotFoundError, IndexError):
            print(f'NO FILE FOUND FOR {airfoil_name}!')
            continue

        # first for loop to gather all integer alfa cases
        check_set = set()
        cases = []
        for line in lines:
            if len(line.split()) < 7:
                continue
            data = get_data_point(line)
            alfa = data[0]
            if alfa == int(alfa) and alfa not in check_set and alfa_min <= alfa <= alfa_max:
                check_set.add(alfa)
                cases.append(data)

        # trailing-edge delta-star sidecar written by run_xfoil (absent for
        # polars produced before the BL dump machinery existed)
        bl_map = read_bl_sidecar(bl_sidecar_path(ofile))
        interp_bl = {}

        # second for loop to attempt to interpolate data for the missing alfa cases
        skip = 0
        missing_alfas = find_missing_alfa(ofile, alfa_min, alfa_max)
        for missing_alfa in missing_alfas:
            upper_check, lower_check = 99., -99.
            upper_data, lower_data = [], []
            for line in lines:
                if len(line.split()) < 7:
                    continue
                dalfa = float(line.split()[0]) - missing_alfa
                if 0 < dalfa < upper_check:
                    upper_check = dalfa
                    upper_data = get_data_point(line)
                elif 0 > dalfa > lower_check:
                    lower_check = dalfa
                    lower_data = get_data_point(line)

            # check if the margin is small enough that linear interpolation make sense
            if upper_check - lower_check <= 2.0:
                cases.append(interpolate_data(missing_alfa, upper_data, lower_data))
                if bl_map:
                    interp_bl[missing_alfa] = interpolate_bl(
                        bl_map, missing_alfa, upper_data[0], lower_data[0])
                recovered += 1
            else:
                # since we want a vectorized dataset, incomplete polar will be tossed out
                print(f'{airfoil_name} set abandon!')
                skip = 1
                break

        if skip or not cases:
            continue

        # parameterize airfoil (accepts .dat or .txt coordinate files)
        coords_file = find_airfoil_coords(airfoil_coords_path, airfoil_name, airfoil_suffix)
        chebyshev_poly = fs.fit_spline(coords_file, deg=deg)[0].to_list()

        # merge interpolated delta-star values into the sidecar lookup
        bl_all = dict(bl_map)
        bl_all.update(interp_bl)
        if not bl_map:
            no_sidecar.append(airfoil_name)

        # sort cases in ascending order (alfa1 = -10 ... alfa31 = 20)
        cases = sorted(cases)

        # assemble aoa, cl, cd, cm, Xtop, Xbot, dstar polar data
        new_data = {}
        for i in range(len(cases)):
            dstar_upper, dstar_lower = bl_all.get(round(cases[i][0], 3),
                                                  (float('nan'), float('nan')))
            new_data[f'alfa{i + 1}'] = [cases[i][0]]
            new_data[f'cl{i + 1}'] = [cases[i][1]]
            new_data[f'cd{i + 1}'] = [cases[i][2]]
            new_data[f'cm{i + 1}'] = [cases[i][3]]
            new_data[f'Xtop{i + 1}'] = [cases[i][4]]
            new_data[f'Xbot{i + 1}'] = [cases[i][5]]
            new_data[f'dstu{i + 1}'] = [dstar_upper]
            new_data[f'dstl{i + 1}'] = [dstar_lower]

        # creating the row and append to the frame
        row = pd.DataFrame([[airfoil_name, mach, rn, ncrit] + chebyshev_poly], columns=columns)
        row = pd.concat([row, pd.DataFrame(new_data)], axis=1)
        rows.append(row)

    if not rows:
        print('No polar files extracted!')
        return

    df = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(excel_path) or '.', exist_ok=True)
    df.to_excel(excel_path, index=False, header=True)

    if no_sidecar:
        shown = ', '.join(no_sidecar[:5])
        more = '' if len(no_sidecar) <= 5 else f' (+{len(no_sidecar) - 5} more)'
        print(f'{len(no_sidecar)} polars without a _bl sidecar - '
              f'dstu/dstl filled with NaN: {shown}{more}')
    print(f'Angle of attacks recovered: {recovered}')
    return


def get_data_point(line):
    line_array = line.split()

    # extract alfa, cl, and cd
    data1 = line_array[0:3]

    # extract cm, Top_Xtr, and Bot_Xtr
    data2 = line_array[4::]

    # map variable from string to float
    data = list(map(float, data1 + data2))
    return data


def interpolate_data(missing_alfa, upper_data, lower_data):
    case = [missing_alfa]
    for i in range(1, len(upper_data)):
        coeff = (upper_data[i] - lower_data[i]) / (upper_data[0] - lower_data[0]) * (missing_alfa - lower_data[0]) + lower_data[i]
        case.append(coeff)
    return case


# ====================================================================================
# ==================================  check cases  ===================================
# ====================================================================================
def check_cases(polar_folder, mach, rn, ncrit, airfoils):
    completed, missing = 0, []
    for m_, r_, n_, af in zip(mach, rn, ncrit, airfoils):
        airfoil = get_airfoil_name(af)
        ofile = polar_filename(polar_folder, m_, r_, n_, airfoil)
        if os.path.isfile(ofile):
            completed += 1
        else:
            missing.append((airfoil, float(m_), float(r_), float(n_)))

    print(f'Completed: {completed}/{len(mach)}')
    print(f'Missing: {len(missing)}')
    if missing:
        print('First 10 missing cases:')
        for case in missing[:10]:
            print(f'\t{case[0]} | mach {case[1]:.3f} | Rn {case[2]:.3e} | Ncrit {case[3]:>2.3f}')
    return

