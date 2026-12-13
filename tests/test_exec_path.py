import types
from pathlib import Path

import src.run_xfoil as rx
import src.sweep as sweep_mod


def _minimal_cfg(tmp_path, exec_path):
    return rx.XFoilConfig(
        airfoil_path=str(tmp_path / "airfoil.dat"),
        mach=0.15,
        re=2e5,
        ncrit=9,
        panels=160,
        ifile=str(tmp_path / "xfoil.in"),
        ofile=str(tmp_path / "polar.txt"),
        scratch_dir=str(tmp_path),
        logfile=str(tmp_path / "case.log"),
        start_alfa=0,
        end_alfa=1,
        alfa_step=0.2,
        panel_recon=False,
        tripped=False,
        verbose=0,
        timeout=10,
        exec_path=exec_path,
        budget_s=None,
    )


def test_call_xfoil_uses_configured_exec_path(tmp_path, monkeypatch):
    cfg = _minimal_cfg(tmp_path, "/tmp/fake-xfoil")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(rx.subprocess, "run", fake_run)
    rx.call_xfoil(cfg)

    assert commands == [["/tmp/fake-xfoil"]]


def test_run_list_forwards_exec_path(monkeypatch):
    calls = []
    monkeypatch.setattr(rx, "run_xfoil", lambda *a, **k: calls.append((a, k)))
    rx.run_list(["a.dat"], [0.15], [2e5], [9], exec_path="/tmp/fake-xfoil")

    assert calls[0][1]["exec_path"] == "/tmp/fake-xfoil"


def test_sweep_forwards_exec_path(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sweep_mod, "run_xfoil",
                        lambda *a, **k: calls.append((a, k)))

    airfoil = Path(tmp_path) / "naca0012.dat"
    airfoil.write_text("NACA0012\n0 0\n1 0\n")

    sweep_mod.sweep([str(airfoil)], n_cores=1, verbose=0,
                    polar_folder=str(tmp_path / "polar"),
                    exec_path="/tmp/fake-xfoil")

    assert calls[0][1]["exec_path"] == "/tmp/fake-xfoil"
