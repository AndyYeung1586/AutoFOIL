"""AutoFOIL example: standalone XFOIL watchdog.

Kills XFOIL processes older than 180 seconds, scanning every 20 seconds.
Sweeps arm the same watchdog automatically; this script is for running it
alongside an external or manual XFOIL session.

    python examples/job_monitor.py
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.xfoil_job_monitor import monitor, process_names  # noqa: E402


def main():
    names = process_names()
    print(f'[INFO] xfoil monitor: killing {"/".join(names)} older than 180 s '
          '(scan every 20 s)', flush=True)
    monitor(names=names)


if __name__ == '__main__':
    main()
