"""
_paths.py
Location of the packaged XFOIL binaries and XFOIL filename sanitising.

BIN_DIR is package infrastructure; callers choose which executable to run
and pass it to run_xfoil(exec_path=...).
"""
import ctypes
import os
from pathlib import Path

BIN_DIR = Path(os.environ.get(
    "AUTOFOIL_BIN", Path(__file__).resolve().parent.parent / "bin"))

# XFOIL 6.99 reads filenames into a fixed CHARACTER*64 buffer. Fields of
# 64+ characters are silently mangled: the value collapses to its first
# character ("File OPEN error.  Nonexistent file:  C"), while PACC quietly
# truncates the name. Every filename handed to xfoil must be space-free and
# at most MAX_XFOIL_NAME characters.
MAX_XFOIL_NAME = 63


def is_xfoil_name(name):
    """True when xfoil can parse this filename/path unchanged."""
    name = str(name)
    return ' ' not in name and len(name) <= MAX_XFOIL_NAME


def _short_path(path):
    """Windows 8.3 short form of a full path, or None if unavailable."""
    if os.name != 'nt':
        return None
    buffer = ctypes.create_unicode_buffer(1024)
    length = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, 1024)
    if length == 0 or length >= 1024:
        return None
    return buffer.value


def to_xfoil_path(path):
    """Return an XFOIL parser safe path.

    XFOIL's Fortran command parser cannot handle spaces in file paths, and
    it mangles names longer than MAX_XFOIL_NAME characters. Candidates are
    tried in order: CWD-relative, absolute, 8.3 short form. The first one
    that is space-free and short enough wins.

    The returned path may be relative to the *current* working directory, so
    it is only valid for an xfoil process started with the same CWD. The
    canonical driver does not rely on this: run_xfoil() copies the airfoil
    into a scratch directory and hands xfoil bare filenames only.
    """
    path = str(path)
    candidates = []

    # 1) prefer a CWD-relative path (short, no drive letters, no spaces in
    #    the historical campaign layout)
    try:
        candidates.append(os.path.relpath(path, os.getcwd()))
    except ValueError:  # e.g. target on a different drive
        pass

    # 2) the absolute path as given
    candidates.append(path)

    # 3) 8.3 short form for the whole path
    short = _short_path(path)
    if short:
        candidates.append(short)

    for candidate in candidates:
        candidate = candidate.replace('\\', '/')
        if is_xfoil_name(candidate):
            return candidate

    raise OSError(
        f'XFOIL cannot open "{path}": names must be space-free and at most '
        f'{MAX_XFOIL_NAME} characters, and no shorter (relative or 8.3) form '
        f'is available. Move the workspace to a shorter path, or let '
        f'src.run_xfoil copy the file into a scratch directory.')
