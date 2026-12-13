"""
xfoil_job_monitor.py -- kill stale XFOIL jobs.

Rule (user-set): any XFOIL process older than max_age_s (default 180 s) is
killed -- if a case takes more than 5 minutes it is not worth it. Every kill
is printed with flush=True so the log stays live.

Process names are configurable so the watchdog works with the Windows
xfoil.exe, a native Linux xfoil, or a custom-named build. Pass exec_path to
start_monitor()/get_pids() and the executable's basename is matched too.
"""

import os
import threading
import time

import psutil


DEFAULT_PROCESS_NAMES = ('xfoil', 'xfoil.exe')


def _normalise_names(names=None):
    if names is None:
        return set(DEFAULT_PROCESS_NAMES)
    if isinstance(names, str):
        names = (names,)
    return {str(name).lower() for name in names if name}


def process_names(exec_path=None, names=None):
    """Return the lower-case process names this watchdog should match.

    Defaults always include both the Windows and native Linux names. A custom
    executable adds its basename and extension-less stem, e.g.
    /opt/xfoil/bin/xfoil-linux -> {'xfoil', 'xfoil.exe', 'xfoil-linux'}.
    """
    wanted = _normalise_names(names) if names is not None else set(DEFAULT_PROCESS_NAMES)
    if exec_path:
        base = os.path.basename(str(exec_path).replace('\\', '/')).lower()
        if base:
            wanted.add(base)
            wanted.add(os.path.splitext(base)[0])
    return tuple(sorted(wanted))


def _matches(proc, names):
    """True when a psutil process matches one of the configured names."""
    try:
        if (proc.name() or '').lower() in names:
            return True
        # Fall back to the executable path: on Linux the process name is
        # truncated to 15 characters and can differ for symlinked binaries.
        exe = os.path.basename(proc.exe()).lower()
    except (psutil.Error, OSError):
        return False
    return exe in names


def get_pids(names=None):
    """[(pid, create_time)] for every live matching XFOIL process."""
    wanted = set(process_names(names=names))
    out = []
    for proc in psutil.process_iter(['pid', 'name', 'create_time']):
        try:
            if _matches(proc, wanted):
                out.append((proc.info['pid'], proc.info['create_time']))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def kill_xfoil_pid(pid, names=None):
    """Kill a matching XFOIL process by PID.

    The name is re-checked so a recycled PID (the original process exited
    between scan and kill) is never killed by mistake.
    """
    wanted = set(process_names(names=names))
    try:
        proc = psutil.Process(pid)
        if not _matches(proc, wanted):
            print(f'[SKIP] PID {pid} is {proc.name()}, not an XFOIL process',
                  flush=True)
            return
        proc.kill()
        print(f'[KILL] {proc.name()} (PID={pid}) killed', flush=True)
    except psutil.NoSuchProcess:
        print(f'[INFO] PID {pid} already gone', flush=True)
    except psutil.AccessDenied:
        print(f'[ERROR] access denied for PID {pid}', flush=True)


def monitor(scan_interval_s=20.0, max_age_s=180.0, names=None):
    """Watchdog loop: kill matching processes older than max_age_s."""
    wanted = process_names(names=names)
    while True:
        time.sleep(scan_interval_s)
        now = time.time()
        for pid, created in get_pids(wanted):
            if created is None:
                continue
            age = now - created
            if age > max_age_s:
                print(f'[STALE] xfoil (PID={pid}) age {age:.0f} s '
                      f'> {max_age_s:.0f} s', flush=True)
                kill_xfoil_pid(pid, wanted)


def start_monitor(scan_interval_s=20.0, max_age_s=180.0, exec_path=None, names=None):
    """Run the watchdog in a daemon thread (dies with the process)."""
    wanted = process_names(exec_path=exec_path, names=names)
    thread = threading.Thread(
        target=monitor,
        kwargs={'scan_interval_s': scan_interval_s,
                'max_age_s': max_age_s,
                'names': wanted},
        daemon=True,
        name='xfoil_job_monitor',
    )
    thread.start()
    return thread
