import re
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc


# ================================================================
# Sampling ranges (existing range of flow conditions)
# ================================================================
MACH_MIN, MACH_MAX = 0.3, 0.9
NCRIT_MIN, NCRIT_MAX = 0.0, 10.0
RN_NOMINAL_FACTOR = 2e6 / 0.3  # nominal Re per mach as min mach
RN_LOW_FACTOR, RN_HIGH_FACTOR = 0.5, 2.0


def sort_key(s):
    """Sort airfoil names naturally (airfoil_2 < airfoil_10) for a consistent, repeatable ordering."""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]


def nominal_rn(mach):
    """nominal Reynolds number for a rotor blade at a given mach number"""
    return RN_NOMINAL_FACTOR * mach


@dataclass(repr=False)
class SobolSpace:
    """Configurable Sobol sampling space over the XFOIL run matrix.

    Each unit-cube Sobol coordinate drives one axis:

        column 0 -> mach    (bounds: mach)
        column 1 -> ncrit   (bounds: ncrit)
        column 2 -> Reynolds number (bounds: rn in absolute mode, or
                     rn_factor * nominal_rn(mach) in factor mode)
        column 3 -> airfoil index (uniform over a sorted airfoil list)

    The column order matches the historical campaign generator
    (generate_sobol_samples_with_airfoil), so a SobolSpace built with the
    legacy default bounds reproduces past campaign sequences bitwise; returned
    arrays follow the run_xfoil argument order (mach, rn, ncrit[, airfoils]).

    Reynolds number is sampled in one of two modes (mutually exclusive):
        absolute - rn=(rn_min, rn_max) bounds, independent of mach
        factor   - rn_factor=(lo, hi) multiplies nominal_rn(mach)

    A degenerate bound (lo == hi, e.g. mach=(0.15, 0.15) or a bare scalar)
    fixes that axis. Note: scipy's Sobol ignores seed unless scramble=True.
    """
    mach: tuple = (MACH_MIN, MACH_MAX)
    ncrit: tuple = (NCRIT_MIN, NCRIT_MAX)
    rn: tuple = None
    rn_factor: tuple = None
    rn_nominal_factor: float = RN_NOMINAL_FACTOR
    seed: int = None
    scramble: bool = False
    start_idx: int = 0
    mach_decimals: int = 3
    rn_step: float = 1000.0
    ncrit_decimals: int = 3

    def __post_init__(self):
        self.mach = self._as_bounds(self.mach)
        self.ncrit = self._as_bounds(self.ncrit)
        if self.rn is not None and self.rn_factor is not None:
            raise ValueError('Specify either rn (absolute Re bounds) or rn_factor, not both.')
        if self.rn is not None:
            self.rn = self._as_bounds(self.rn)
        elif self.rn_factor is None:
            self.rn_factor = (RN_LOW_FACTOR, RN_HIGH_FACTOR)  # legacy default
        else:
            self.rn_factor = self._as_bounds(self.rn_factor)

    @staticmethod
    def _as_bounds(value):
        """Coerce a scalar to a fixed (scalar, scalar) bound and validate ordering."""
        if np.isscalar(value):
            value = (float(value), float(value))
        lo, hi = (float(value[0]), float(value[1]))
        if lo > hi:
            raise ValueError(f'Invalid bounds ({lo}, {hi}): min must not exceed max.')
        return (lo, hi)

    def nominal_rn(self, mach):
        """nominal Reynolds number for a rotor blade at the given mach number(s)"""
        return self.rn_nominal_factor * mach

    def sample(self, n_samples, airfoils=None):
        """Draw n_samples cases from the space.

        Returns (mach, rn, ncrit) arrays, or (mach, rn, ncrit, airfoil_paths)
        when an airfoils list (paths/patterns) is given as the 4th dimension.
        """
        if airfoils is not None:
            # sort airfoils first for a consistent and repeatable index mapping
            airfoil_list = sorted(airfoils, key=sort_key)
            n_airfoils = len(airfoil_list)
            if n_airfoils == 0:
                raise ValueError('airfoils must contain at least one path.')

        sampler = qmc.Sobol(d=4 if airfoils is not None else 3,
                            scramble=self.scramble, seed=self.seed)
        samples = sampler.random(self.start_idx + n_samples)
        samples = samples[self.start_idx:]

        # map [0,1] to the configured physical ranges
        mach = self._map(self.mach, samples[:, 0])
        ncrit = self._map(self.ncrit, samples[:, 1])
        if self.rn is not None:
            rn = self._map(self.rn, samples[:, 2])
        else:
            rn_nom = self.nominal_rn(mach)
            lo, hi = self.rn_factor
            rn = lo * rn_nom + samples[:, 2] * (hi * rn_nom - lo * rn_nom)

        # map the airfoil dimension to a uniform index
        if airfoils is not None:
            airfoil_idx = np.clip((samples[:, 3] * n_airfoils).astype(int), 0, n_airfoils - 1)
            airfoil_choices = np.array(airfoil_list)[airfoil_idx]

        # round to desired increments for xfoil
        mach = np.round(mach, self.mach_decimals)
        if self.rn_step:
            rn = np.round(rn / self.rn_step) * self.rn_step
        ncrit = np.round(ncrit, self.ncrit_decimals)

        if airfoils is not None:
            return mach, rn, ncrit, airfoil_choices
        return mach, rn, ncrit

    @staticmethod
    def _map(bounds, u):
        """stretch a unit-cube coordinate onto a (lo, hi) bound"""
        lo, hi = bounds
        return lo + u * (hi - lo)

    def __repr__(self):
        def fmt(x):
            return f'{x:g}'

        def bounds_text(bounds):
            lo, hi = bounds
            return f'{fmt(lo)}-{fmt(hi)}' if lo != hi else f'{fmt(lo)} (fixed)'

        if self.rn is not None:
            re_text = bounds_text(self.rn)
        else:
            lo, hi = self.rn_factor
            re_text = f'{lo:g}-{hi:g}x nominal Re'

        config = f'seed={self.seed}, scramble={self.scramble}, start_idx={self.start_idx}'
        return (f'SobolSpace(mach={bounds_text(self.mach)}, ncrit={bounds_text(self.ncrit)}, '
                f're={re_text}, {config})')


# ================================================================
# legacy samplers (kept for exact backward compatibility)
# ================================================================
def generate_sobol_samples(n_samples, seed=None, scramble=False, start_idx=0):
    """Legacy 3-axis generator, kept for backward compatibility.

    Note: this pre-SobolSpace helper maps rn onto column 1 and ncrit onto
    column 2 - swapped relative to SobolSpace - so its output does not match
    SobolSpace.sample() even with identical bounds.
    """
    # create Sobol generator
    sampler = qmc.Sobol(d=3, scramble=scramble, seed=seed)
    samples = sampler.random(start_idx + n_samples)
    samples = samples[start_idx:]

    # map [0,1] to physical ranges
    mach = MACH_MIN + samples[:, 0] * (MACH_MAX - MACH_MIN)
    ncrit = NCRIT_MIN + samples[:, 2] * (NCRIT_MAX - NCRIT_MIN)

    # compute nominal rn for each mach
    rn_nom = nominal_rn(mach)

    # vary rn from RN_LOW_FACTOR*rn_nom to RN_HIGH_FACTOR*rn_nom
    rn = RN_LOW_FACTOR * rn_nom + samples[:, 1] * (RN_HIGH_FACTOR * rn_nom - RN_LOW_FACTOR * rn_nom)

    # round to desired increments for xfoil
    mach = np.round(mach, 3)
    rn = np.round(rn / 1000) * 1000
    ncrit = np.round(ncrit, 3)
    return mach, rn, ncrit


def generate_lhc_samples(n_samples, seed=None):
    """Legacy 3-axis Latin-Hypercube generator, kept for backward compatibility."""
    # create LHC sampler
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    samples = sampler.random(n_samples)

    # map [0,1] to physical ranges
    mach = MACH_MIN + samples[:, 0] * (MACH_MAX - MACH_MIN)
    ncrit = NCRIT_MIN + samples[:, 2] * (NCRIT_MAX - NCRIT_MIN)

    # compute nominal rn for each mach
    rn_nom = nominal_rn(mach)

    # vary rn from RN_LOW_FACTOR*rn_nom to RN_HIGH_FACTOR*rn_nom
    rn = RN_LOW_FACTOR * rn_nom + samples[:, 1] * (RN_HIGH_FACTOR * rn_nom - RN_LOW_FACTOR * rn_nom)

    # round to desired increments for xfoil
    mach = np.round(mach, 3)
    rn = np.round(rn / 1000) * 1000
    ncrit = np.round(ncrit, 3)

    return mach, rn, ncrit


def generate_sobol_samples_with_airfoil(n_samples, airfoil_list, seed=None, scramble=False, m=None, start_idx=0):
    """Legacy 4-axis campaign generator, kept for backward compatibility.

    Thin wrapper around SobolSpace that reproduces the historical sampling
    (MACH_MIN-MACH_MAX, NCRIT_MIN-NCRIT_MAX, RN 0.5-2.0x nominal per mach)
    exactly; pass m to fix mach for every case.
    """
    space = SobolSpace(
        mach=(m, m) if m is not None else (MACH_MIN, MACH_MAX),
        ncrit=(NCRIT_MIN, NCRIT_MAX),
        rn_factor=(RN_LOW_FACTOR, RN_HIGH_FACTOR),
        seed=seed,
        scramble=scramble,
        start_idx=start_idx,
    )
    return space.sample(n_samples, airfoils=airfoil_list)
