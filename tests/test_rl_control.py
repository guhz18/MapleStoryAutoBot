import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot import rl_control


def test_flywheel_summaries_cover_all_modes(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "flywheel_dodge_state.json").write_text(json.dumps({
        "mode": "dodge",
        "status": "running_cycle",
        "pid": 12345,
        "current_cycle": 7,
        "cycles_completed": 6,
        "current_policy": "bot/rl_models/models/dodge/ppo.pt",
        "history": [{"cycle": 6}],
    }), encoding="utf-8")
    (runtime / "flywheel_balanced_state.json").write_text(json.dumps({
        "mode": "balanced",
        "status": "stopped_manually",
        "current_cycle": 3,
        "cycles_completed": 2,
    }), encoding="utf-8")
    monkeypatch.setattr(rl_control, "_pid_alive",
                        lambda pid: pid == 12345)
    summaries = rl_control.flywheel_summaries(runtime)
    assert [item["mode"] for item in summaries] == [
        "balanced", "dodge", "berserk"]
    by_mode = {item["mode"]: item for item in summaries}
    assert by_mode["balanced"]["status"] == "stopped_manually"
    assert by_mode["balanced"]["active"] is False
    assert by_mode["dodge"]["active"] is True
    assert by_mode["dodge"]["current_cycle"] == 7
    assert by_mode["dodge"]["history_tail"] == [{"cycle": 6}]
    assert by_mode["berserk"]["status"] == "not_started"
    assert by_mode["berserk"]["can_resume"] is False


def test_policy_catalog_lists_checkpoints(tmp_path):
    models = tmp_path / "models"
    (models / "dodge").mkdir(parents=True)
    (models / "dodge" / "dodge_motion_pppo_001.pt").write_bytes(b"x")
    (models / "dodge" / "dodge_motion_pppo_001.pt.rejected.json").write_text(
        "{}", encoding="utf-8")
    catalog = rl_control.policy_catalog(models)
    assert len(catalog) == 1
    assert catalog[0]["name"] == "dodge_motion_pppo_001.pt"
    assert catalog[0]["mode"] == "dodge"


def test_start_flywheel_builds_resume_command(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    models = tmp_path / "models"
    logs = tmp_path / "logs"
    runtime.mkdir()
    models.mkdir()
    (runtime / "flywheel_dodge_state.json").write_text(json.dumps({
        "mode": "dodge", "status": "stopped_manually",
        "current_policy": "unused.pt",
    }), encoding="utf-8")
    monkeypatch.setattr(rl_control, "_training_processes",
                        lambda include_live=False: ([], None))
    monkeypatch.setattr(rl_control, "_admin_live_jobs",
                        lambda: ([], None))
    monkeypatch.setattr(rl_control, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(rl_control, "STOP_FILE", tmp_path / "STOP")
    monkeypatch.setattr(rl_control.time, "sleep", lambda _seconds: None)

    created = {}

    class _Proc:
        pid = 4321

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        created["cmd"] = cmd
        created["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(rl_control.subprocess, "Popen", fake_popen)
    result = rl_control.start_flywheel(
        mode="dodge", fresh=False, cycles=3,
        runtime_dir=runtime, models_dir=models, logs_dir=logs)
    assert result["ok"] is True
    assert result["pid"] == 4321
    assert "--mode" in created["cmd"]
    assert "dodge" in created["cmd"]
    assert "--cycles" in created["cmd"]
    assert "3" in created["cmd"]
    assert "--fresh" not in created["cmd"]
    assert created["kwargs"]["cwd"] == str(rl_control.ROOT)


def test_start_flywheel_fresh_requires_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_control, "_training_processes",
                        lambda include_live=False: ([], None))
    monkeypatch.setattr(rl_control, "_admin_live_jobs",
                        lambda: ([], None))
    monkeypatch.setattr(rl_control, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(rl_control, "STOP_FILE", tmp_path / "STOP")
    with pytest.raises(ValueError):
        rl_control.start_flywheel(
            mode="berserk", fresh=True, policy=None,
            runtime_dir=tmp_path / "runtime",
            models_dir=tmp_path / "models",
            logs_dir=tmp_path / "logs")


def test_stop_flywheels_kills_children_and_marks_state(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    state = runtime / "flywheel_dodge_state.json"
    state.write_text(json.dumps({
        "mode": "dodge",
        "status": "running_cycle",
        "pid": 999,
        "current_policy": "ppo.pt",
        "history": [],
    }), encoding="utf-8")
    stop_file = tmp_path / "STOP"
    monkeypatch.setattr(rl_control, "STOP_FILE", stop_file)
    alive = {999}
    monkeypatch.setattr(rl_control, "_pid_alive", lambda pid: pid in alive)
    process_calls = {"count": 0}

    def training_processes(include_live=False):
        process_calls["count"] += 1
        return ([{"pid": 999, "command_line": "rl_flywheel.py"}]
                if process_calls["count"] == 1 else []), None

    job_calls = {"count": 0}

    def admin_jobs():
        job_calls["count"] += 1
        return ([{"id": 77, "name": "rl_ppo_dodge", "running": True}]
                if job_calls["count"] == 1 else []), None

    monkeypatch.setattr(rl_control, "_training_processes", training_processes)
    monkeypatch.setattr(rl_control, "_admin_live_jobs", admin_jobs)
    def kill_tree(pid):
        alive.discard(pid)
        return True

    monkeypatch.setattr(rl_control, "_kill_tree", kill_tree)
    monkeypatch.setattr(rl_control, "_admin_call",
                        lambda cmd, **payload: {"ok": True})
    result = rl_control.stop_flywheels(runtime_dir=runtime,
                                       logs_dir=tmp_path / "logs")
    assert result["ok"] is True
    assert result["killed_pids"] == [999]
    assert result["killed_jobs"] == [77]
    assert result["remaining_state_pids"] == []
    updated = json.loads(state.read_text(encoding="utf-8"))
    assert updated["status"] == "stopped_manually"
    assert updated["consecutive_failures"] == 0
    assert updated["pending_output"] is None
    assert stop_file.exists() is False


def test_dashboard_control_post_requires_custom_header(tmp_path, monkeypatch):
    from scripts.rl_dashboard import DashboardServer

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    training = runtime / "training_status.json"
    rollout = runtime / "rollout_status.json"
    training.write_text("{}", encoding="utf-8")
    rollout.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        rl_control, "stop_flywheels",
        lambda **kwargs: {"ok": True, "stopped_modes": ["dodge"]})
    server = DashboardServer(
        ("127.0.0.1", 0), training, rollout,
        runtime_dir=runtime, models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs", control_enabled=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d/api/flywheel/stop" % server.server_address[1]
    try:
        request = urllib.request.Request(
            url, data=b"{}", method="POST",
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=3)
        assert excinfo.value.code == 403

        request.add_header("X-Dashboard-Control", "1")
        with urllib.request.urlopen(request, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["ok"] is True
        assert payload["stopped_modes"] == ["dodge"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
