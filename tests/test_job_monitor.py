import src.xfoil_job_monitor as monitor_mod


def test_process_names_include_native_and_windows_names():
    names = monitor_mod.process_names()
    assert "xfoil" in names
    assert "xfoil.exe" in names


def test_process_names_include_custom_executable():
    names = monitor_mod.process_names("/opt/xfoil/bin/xfoil-linux")
    assert "xfoil-linux" in names


def test_start_monitor_returns_daemon_thread(monkeypatch):
    captured = {}

    class FakeThread:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(monitor_mod.threading, "Thread", FakeThread)
    thread = monitor_mod.start_monitor(
        scan_interval_s=5, max_age_s=10, exec_path="/tmp/xfoil-linux")

    assert isinstance(thread, FakeThread)
    assert captured["daemon"] is True
    assert captured["started"] is True
    assert captured["kwargs"]["scan_interval_s"] == 5
    assert captured["kwargs"]["max_age_s"] == 10
    assert "xfoil-linux" in captured["kwargs"]["names"]


def test_kill_refuses_wrong_process_name(monkeypatch):
    killed = []

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid

        def name(self):
            return "not-xfoil"

        def exe(self):
            return "/tmp/not-xfoil"

        def kill(self):
            killed.append(self.pid)

    monkeypatch.setattr(monitor_mod.psutil, "Process", FakeProcess)
    monitor_mod.kill_xfoil_pid(123, names=["xfoil"])

    assert killed == []
