import importlib.util
import json
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rl_flywheel.py"
    spec = importlib.util.spec_from_file_location("rl_flywheel_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scan_live_log_flags_safety_and_recovery_events(tmp_path):
    module = _load_module()
    log = tmp_path / "live.log"
    log.write_text(
        "channel switch reset complete at dot=(128.5, 125.0)\n"
        "potions look exhausted\n"
        "HP potions look exhausted\n"
        "floor switch failed\n"
        "travel: R2 climb failed\n"
        "lie detector attempt 1: outcome=completed detail=box gone\n"
        "stop requested: F9\n",
        encoding="utf-8",
    )
    result = module._scan_live_log(log)
    assert result["channel_resets"] == 1
    assert result["potions_exhausted"] is True
    assert result["manual_stop"] is True
    assert result["lie_detector_detections"] == 0
    assert result["critical_warning"] is False
    assert result["floor_switch_failures"] == 1
    assert result["r2_climb_failures"] == 1


def test_scan_live_log_marks_failed_lie_and_account_warning_critical(tmp_path):
    module = _load_module()
    log = tmp_path / "live.log"
    log.write_text(
        "lie detector attempt 1: outcome=failed detail=box still there\n"
        "ACCOUNT WARNING: illegal program detected\n",
        encoding="utf-8",
    )
    result = module._scan_live_log(log)
    assert result["lie_detector_failures"] == 1
    assert result["critical_warning"] is True
    assert len(result["warning_lines"]) >= 2


def test_scan_live_log_clears_critical_after_handled_lie_recovery(tmp_path):
    module = _load_module()
    log = tmp_path / "live.log"
    log.write_text(
        "lie detector attempt 1: outcome=failed detail=dark aftermath\n"
        "recoverable lie failure: waiting for the Truth Booth/warning\n"
        "lie recovery: truth booth/warning result=warning_dismissed\n"
        "lie detector failure handled; recovered to hidden map\n",
        encoding="utf-8",
    )
    result = module._scan_live_log(log)
    assert result["lie_detector_failures"] == 1
    assert result["lie_detector_recoveries"] == 1
    assert result["critical_warning"] is False
    assert len(result["warning_lines"]) >= 1


def test_scan_live_log_flags_stationary_stop_as_abnormal(tmp_path):
    module = _load_module()
    log = tmp_path / "live.log"
    log.write_text(
        "live bot stopped: stationary recovery failed\n"
        "live bot stopped: duration reached\n"
        "live bot stopped: STOP file\n",
        encoding="utf-8",
    )
    result = module._scan_live_log(log)
    assert result["abnormal_stops"] == ["stationary recovery failed"]


def test_quality_gate_rejects_abnormal_live_stop():
    module = _load_module()
    args = type("Args", (), {
        "quality_max_value_loss": 50.0,
        "quality_min_mean_reward": -0.75,
        "quality_max_no_kill_penalty": 800.0,
        "quality_min_transitions": 500,
        "quality_min_progress": 3,
        "quality_max_floor_switch_failures": 1,
    })()
    metrics = {
        "no_kill_penalty_total": 1.0,
        "transitions": 608,
        "progress_events": 3,
    }
    report = {"value_loss": 1.0, "mean_reward": -0.2}
    events = {"abnormal_stops": ["stationary recovery failed"]}
    reasons = module._quality_reasons(metrics, report, events, args)
    assert any("abnormal live stop" in reason for reason in reasons)


def test_rollback_policy_walks_back_through_completed_checkpoints(tmp_path):
    module = _load_module()
    paths = []
    for index in range(3):
        path = tmp_path / f"policy_{index}.pt"
        path.write_bytes(b"policy")
        paths.append(str(path))
    state = {
        "current_policy": paths[2],
        "consecutive_failures": 3,
        "history": [
            {"status": "completed", "output": paths[0]},
            {"status": "rejected", "output": str(tmp_path / "bad.pt")},
            {"status": "completed", "output": paths[1]},
            {"status": "completed", "output": paths[2]},
        ],
    }
    log = []
    assert module._rollback_policy(state, log.append, "quality")
    assert state["current_policy"] == paths[1]
    assert state["consecutive_failures"] == 0
    assert state["rollbacks"][0]["reason"] == "quality"
    assert module._rollback_policy(state, log.append, "again")
    assert state["current_policy"] == paths[0]


def test_rollback_policy_accepts_relative_portable_state(tmp_path, monkeypatch):
    module = _load_module()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    models = tmp_path / "bot" / "rl_models" / "models" / "dodge"
    models.mkdir(parents=True)
    names = []
    for index in range(3):
        path = models / f"policy_{index}.pt"
        path.write_bytes(b"policy")
        names.append(path.relative_to(tmp_path).as_posix())
    state = {
        "current_policy": names[2],
        "initial_policy": names[0],
        "history": [
            {"status": "completed", "output": names[0]},
            {"status": "completed", "output": names[1]},
            {"status": "completed", "output": names[2]},
        ],
    }
    assert module._rollback_policy(state, lambda _message: None, "quality")
    assert Path(state["current_policy"]).resolve() == (
        tmp_path / names[1]).resolve()


def test_next_ppo_path_is_sequential(tmp_path):
    module = _load_module()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "balanced_motion_ppo_001.pt").write_bytes(b"x")
    (model_dir / "balanced_motion_ppo_003.pt").write_bytes(b"x")
    result = module._next_ppo_path(model_dir, "balanced")
    assert result.name == "balanced_motion_ppo_004.pt"


def test_metrics_summarize_whiff_and_rates(tmp_path):
    module = _load_module()
    record = tmp_path / "rollout"
    record.mkdir()
    summary = {
        "transitions": 100,
        "episodes": 2,
        "rates": {"wall_seconds": 60.0},
        "tracker": {
            "kills": 3,
            "clean_kills": 1,
            "exp_gain_total": 2.0,
            "hp_lost": 4.0,
            "pickups": 5,
            "pickup_attempts": 6,
            "whiff_steps": 10,
            "engage_steps": 30,
        },
    }
    (record / "summary_20260101_000000.json").write_text(
        json.dumps(summary), encoding="utf-8")
    result = module._metrics(record)
    assert result is not None
    assert result["progress_per_minute"] == 3.0
    assert result["exp_per_minute"] == 2.0
    assert result["whiff_rate"] == 0.25
    assert result["attack_steps"] == 40


def test_dashboard_snapshot_includes_flywheel_state(tmp_path):
    from scripts.rl_dashboard import build_snapshot

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    training = runtime / "training_status.json"
    rollout = runtime / "rollout_status.json"
    training.write_text(json.dumps({"kind": "training", "status": "done"}), encoding="utf-8")
    rollout.write_text(json.dumps({"kind": "rollout", "status": "done"}), encoding="utf-8")
    flywheel = runtime / "flywheel_balanced_state.json"
    flywheel.write_text(json.dumps({
        "status": "running_cycle",
        "current_cycle": 3,
        "current_policy": "ppo_003.pt",
        "history": [],
    }), encoding="utf-8")
    snapshot = build_snapshot(training, rollout)
    assert snapshot["flywheel"]["current_cycle"] == 3
    assert snapshot["flywheel"]["current_policy"] == "ppo_003.pt"


def test_quality_gate_rejects_rope_stuck_run():
    module = _load_module()
    args = type("Args", (), {
        "quality_max_value_loss": 50.0,
        "quality_min_mean_reward": -0.75,
        "quality_max_no_kill_penalty": 800.0,
        "quality_min_transitions": 500,
        "quality_min_progress": 3,
        "quality_max_floor_switch_failures": 1,
    })()
    metrics = {
        "no_kill_penalty_total": 1415.47,
        "transitions": 1284,
        "progress_events": 6,
    }
    report = {"value_loss": 390.78, "mean_reward": -1.137}
    events = {"floor_switch_failures": 13}
    reasons = module._quality_reasons(metrics, report, events, args)
    assert any("value_loss" in reason for reason in reasons)
    assert any("no_kill" in reason for reason in reasons)
    assert any("floor_switch" in reason for reason in reasons)


def test_quality_gate_accepts_recovered_floor_switch_failures():
    module = _load_module()
    args = type("Args", (), {
        "quality_max_value_loss": 50.0,
        "quality_min_mean_reward": -0.75,
        "quality_max_no_kill_penalty": 800.0,
        "quality_min_transitions": 500,
        "quality_min_progress": 3,
        "quality_max_floor_switch_failures": 1,
    })()
    metrics = {
        "no_kill_penalty_total": 12.0,
        "transitions": 1284,
        "progress_events": 6,
    }
    report = {"value_loss": 1.0, "mean_reward": -0.2}
    events = {"floor_switch_failures": 3, "floor_switch_recoveries": 1}
    reasons = module._quality_reasons(metrics, report, events, args)
    assert not any("floor_switch" in reason for reason in reasons)
