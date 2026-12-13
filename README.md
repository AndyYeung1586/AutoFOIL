# AutoFOIL

Standalone XFOIL automation package for airfoil polar sweeps.

`src/` contains the canonical drivers and utilities, `bin/` holds the
packaged XFOIL executables, and `examples/` contains the user-facing
scripts. Callers select the XFOIL executable with
`run_xfoil(exec_path=...)` and `sweep(exec_path=...)`.

## Layout

```text
AutoFOIL/
  bin/
    xfoil.exe        packaged Windows build; native binaries also supported
    pplot.exe
    pxplot.exe

  src/               package `src`
    _paths.py             package `bin/` location and XFOIL filename sanitising
    run_xfoil.py          canonical driver
    sweep.py              flexible sweep driver (airfoil/mach/Re/ncrit/Sobol)
    xfoil_sampler.py      Sobol/LHC run-matrix generation
    xfoil_job_monitor.py  watchdog that kills hung XFOIL processes
    xfoil_plotter.py      dataset distribution plots
    fit_spline.py         bundled CST/Chebyshev parameterisation
    convert_XFOIL_polar_to_tecplot.py
    plotting_utils.py

  examples/          sample scripts and CLIs
    run_polar.py
    sweep.py
    sobol_space.py
    fit_spline.py
    convert_all.py
    job_monitor.py
    plot_dataset.py
    data/            tracked sample airfoils and LRe_airfoils collection
    polar_outputs/   generated outputs (gitignored)
    figure/          generated figures (gitignored)

  tests/             unit and import tests
  pyproject.toml
  requirements.txt
```

## Install

Python 3.10+:

```bash
python -m pip install -e .
# development
python -m pip install -e ".[dev]"
```

Dependencies:

| Package      | Used by                                          |
| ------------ | ------------------------------------------------ |
| `numpy`      | driver, sweeps, sampler, CST fit, plots          |
| `pandas`     | `extract_polar`, `fit_spline`, `xfoil_plotter`   |
| `scipy`      | `xfoil_sampler`                                  |
| `tqdm`       | `run_xfoil`, `sweep`                             |
| `matplotlib` | `plotting_utils`, `xfoil_plotter`, `fit_spline`  |
| `psutil`     | `xfoil_job_monitor`                              |
| `openpyxl`   | `extract_polar`, `plot_dataset.py`               |

## Quick start

From the repository root:

```bash
# one XFOIL polar
python examples/run_polar.py

# sweep XFOIL over Reynolds numbers / airfoils / Mach / Ncrit
# (sweeps auto-arm the XFOIL watchdog)
python examples/sweep.py

# standalone watchdog
python examples/job_monitor.py

# Sobol run-matrix visualization
python examples/sobol_space.py

# CST/Chebyshev fit + reconstruction
python examples/fit_spline.py

# merge polars into one multi-zone Tecplot file
python examples/convert_all.py [polar_folder] [out_file]

# plot an achieved dataset against intended sampling
python examples/plot_dataset.py \
    --data path/to/dataset.xlsx \
    --airfoils examples/data/LRe_airfoils \
    --out-dir figure
```

Programmatic use:

```python
from src._paths import BIN_DIR
from src.run_xfoil import run_xfoil

run_xfoil(
    "path/to/airfoil.dat",
    mach=0.15,
    rn=6e4,
    ncrit=9,
    polar_folder="polar_outputs",
    panels=199,
    verbose=1,
    timeout=60,
    exec_path=BIN_DIR / "xfoil.exe",   # or a native XFOIL binary
)
```

## Executable selection

`bin/xfoil.exe` is the tracked Windows build. A native XFOIL binary can be
used by passing its path as `exec_path`. The entry scripts define an
`EXEC_PATH` constant for this; change it to your native binary when needed.

`src/_paths.BIN_DIR` defaults to the repository `bin/` directory and can be
overridden with the `AUTOFOIL_BIN` environment variable.

## Outputs for one case

For `polar_folder=P`, `mach=M`, `rn=Re`, `ncrit=N`, and airfoil `A`:

- polar: `P/M{M:.3f}-Re{Re:.3e}-N{N:.3f}-A.txt` (or `-partial.txt`)
- BL sidecar: `P/<same stem>_bl.txt` with columns
  `alfa`, `dstar_te_upper`, `dstar_te_lower`
- log: `P/logs/<case>.log`, kept only when no polar is produced
- scratch dir: `P/.xfoil_XXXXXXXX/`, removed after a successful move

The full XFOIL boundary-layer dump is transient; only the trailing-edge
displacement thickness of both surfaces is retained in the sidecar.

`extract_polar(polar_folder, airfoil_coords_path, excel_path)` converts the
polars and sidecars into an Excel dataset with CST coefficients, per-alpha
`alfa/cl/cd/cm/Xtop/Xbot`, and `dstu/dstl` columns (NaN where a sidecar is
missing).

## Data policy

- Tracked samples: `examples/data/NACA0012.txt`,
  `examples/data/pareto_airfoil_*.txt`, and
  `examples/data/LRe_airfoils/`.
- Additional airfoil collections and generated outputs are intentionally
  untracked; examples may use them from your local checkout.
- `examples/polar_outputs/` and `examples/figure/` are gitignored.

## Tests

```bash
python -m pytest
```

The unit tests cover executable-path propagation, watchdog name matching,
and package/example imports. They do not require a real XFOIL executable.

## Troubleshooting

- **`Nonexistent file: C`** — XFOIL collapses filenames longer than 63
  characters. `run_xfoil()` uses a private scratch directory with short bare
  names; `to_xfoil_path()` raises `OSError` for direct callers.
- **Spaces in paths** — `run_xfoil()` passes only bare filenames to XFOIL.
  Direct callers should use `to_xfoil_path()`.
- **Missing polar** — check `P/logs/<case>.log`; logs are kept only for
  cases that produced no polar.
- **`XFOIL exited with code N`** — the executable ran but failed; check the
  airfoil path, executable path, and polar output directory.
- Run with `verbose=4` to see the scratch directory and the bare `LOAD` /
  `PACC` names written into each XFOIL script.
