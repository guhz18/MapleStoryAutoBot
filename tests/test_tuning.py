import os
import time
from types import SimpleNamespace

import pytest

from bot import run_bot, tuning
from bot.policy import Action


def test_tuning_defaults_and_validation():
    values = tuning.default_values()
    assert values["hp_potion"] == 50
    assert values["mp_potion"] == 0
    assert values["defense_buff_interval"] == 240.0
    assert values["loot_sweep_interval"] == 60.0

    partial = tuning.validate_tuning({"hp_potion": "55", "mp_potion": "0",
                                      "loot_sweep_interval": "90"})
    assert partial["hp_potion"] == 55
    assert partial["loot_sweep_interval"] == 90.0
    assert partial["defense_buff_interval"] == 240.0

    with pytest.raises(tuning.TuningError):
        tuning.validate_tuning({"hp_potion": 101})
    with pytest.raises(tuning.TuningError):
        tuning.validate_tuning({"mp_potion": -1})
    with pytest.raises(tuning.TuningError):
        tuning.validate_tuning({"hp_potion": "abc"})
    with pytest.raises(tuning.TuningError):
        tuning.validate_tuning({"defense_buff_interval": 29})


def test_tuning_file_roundtrip(tmp_path):
    path = tmp_path / "tuning.json"
    values = tuning.default_values()
    values["hp_potion"] = 42
    values["loot_sweep_interval"] = 90.0
    written = tuning.write_tuning_file(path, values)
    assert tuning.load_tuning_file(path) == written

    path.write_text('{"hp_potion": 44}', encoding="utf-8")
    loaded = tuning.load_tuning_file(path)
    assert loaded["hp_potion"] == 44
    assert loaded["mp_potion"] == 0
    assert loaded["defense_buff_interval"] == 240.0


def test_apply_tuning_updates_model_and_args():
    bot = object.__new__(run_bot.LiveBot)
    bot.model = SimpleNamespace(hp_potion_threshold=0, mp_potion_threshold=0)
    bot.args = SimpleNamespace(floor_dwell=45.0, empty_switch=4.0,
                               pickup_interval=0.45)
    bot.defense_buff_interval = 0.0
    bot.hp_probe_interval = 0.0
    bot.loot_sweep_interval = 0.0
    bot.next_defense_buff_at = 0.0
    bot.next_hp_probe_at = 0.0
    bot.next_loot_sweep_at = 0.0
    resampled = []
    bot.sample_floor_dwell = lambda: resampled.append("floor") or 50.0
    bot.sample_empty_switch = lambda: resampled.append("empty") or 6.0

    values = tuning.default_values()
    values.update({
        "hp_potion": 55, "mp_potion": 10,
        "defense_buff_interval": 300.0, "hp_probe_interval": 9.0,
        "loot_sweep_interval": 75.0, "floor_dwell": 60.0,
        "empty_switch": 6.0, "pickup_interval": 0.5,
    })
    bot.apply_tuning(values)

    assert bot.model.hp_potion_threshold == 55
    assert bot.model.mp_potion_threshold == 10
    assert bot.defense_buff_interval == 300.0
    assert bot.hp_probe_interval == 9.0
    assert bot.loot_sweep_interval == 75.0
    assert bot.args.floor_dwell == 60.0
    assert bot.args.empty_switch == 6.0
    assert bot.args.pickup_interval == 0.5
    assert bot.floor_dwell_target == 50.0
    assert bot.empty_switch_target == 6.0
    assert resampled == ["floor", "empty"]


def test_load_tuning_reloads_after_file_change(tmp_path):
    path = tmp_path / "tuning.json"
    values = tuning.default_values()
    values["hp_potion"] = 42
    tuning.write_tuning_file(path, values)

    bot = object.__new__(run_bot.LiveBot)
    bot.settings_path = path
    bot._tuning_mtime_ns = None
    bot._tuning_error = ""
    applied = []
    bot.apply_tuning = lambda loaded: applied.append(loaded["hp_potion"])
    bot.log = lambda message: None

    bot.load_tuning()
    assert applied == [42]
    bot.load_tuning()
    assert applied == [42]

    values["hp_potion"] = 43
    tuning.write_tuning_file(path, values)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    bot.load_tuning()
    assert applied == [42, 43]


def test_loot_sweep_due_gating():
    bot = object.__new__(run_bot.LiveBot)
    bot.args = SimpleNamespace(auto_pickup=True)
    bot.dry_rest_mode = False
    bot.sitting = False
    bot.next_loot_sweep_at = 100.0
    bot.model = SimpleNamespace(hp_potion_threshold=50)

    assert bot.loot_sweep_due(100.0, player_visible=True, region="third", hp=51)
    assert not bot.loot_sweep_due(99.9, player_visible=True, region="third", hp=51)
    assert not bot.loot_sweep_due(100.0, player_visible=True, region="third", hp=50)
    assert not bot.loot_sweep_due(100.0, player_visible=True, region="top", hp=80)
    assert not bot.loot_sweep_due(100.0, player_visible=False, region="third", hp=80)
    bot.sitting = True
    assert not bot.loot_sweep_due(100.0, player_visible=True, region="third", hp=80)
    bot.sitting = False
    bot.dry_rest_mode = True
    assert not bot.loot_sweep_due(100.0, player_visible=True, region="third", hp=80)


def test_loot_sweep_action_taps_z_and_schedules(monkeypatch):
    events = []

    class FakeIO:
        def tap(self, key, duration=0.0, settle=0.0):
            events.append(key)

    bot = object.__new__(run_bot.LiveBot)
    bot.sitting = False
    bot.io = FakeIO()
    bot.release_ctrl = lambda: None
    bot.jitter = lambda *args, **kwargs: 0.0
    bot.logs = []
    bot.log = bot.logs.append
    bot.pickup_taps = 0
    bot.pickups = 0
    bot.args = SimpleNamespace(pickup_interval=0.45)
    bot.next_pickup_at = 0.0
    bot.next_loot_sweep_at = 0.0
    bot.loot_sweep_interval = 60.0
    monkeypatch.setattr(run_bot.time, "sleep", lambda seconds: None)

    before = time.time()
    bot.execute(Action("loot_sweep"), SimpleNamespace(), before)
    after = time.time()

    assert events.count("z") == 26
    assert events.count("alt") == 1
    assert bot.pickup_taps == 26
    assert bot.pickups == 1
    assert before + 60.0 <= bot.next_loot_sweep_at <= after + 60.0
