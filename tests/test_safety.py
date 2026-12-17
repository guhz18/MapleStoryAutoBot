from types import SimpleNamespace

import numpy as np
import pytest

from bot import run_bot
from bot.rl.actions import ACTION_NAMES


def test_combat_action_space_excludes_safety_actions():
    assert set(ACTION_NAMES) == {
        "noop", "left", "right", "up", "down", "jump",
        "normal_attack_hold", "normal_attack_tap",
        "strong_attack_hold", "strong_attack_tap",
        "group_attack_hold", "group_attack_tap",
    }
    for name in ("pickup", "drop", "drink_hp", "drink_mp", "sit", "stand",
                 "buff_defense", "loot_sweep"):
        assert name not in ACTION_NAMES


def test_safety_actions_include_potions_rest_pickup_and_evade():
    assert {
        "drink_hp", "drink_mp", "sit", "stand", "wait", "evade", "pickup",
    } <= run_bot.RL_LEGACY_SAFETY_ACTIONS


def test_rl_auto_face_target_selection():
    bot = object.__new__(run_bot.LiveBot)
    bot.model = SimpleNamespace(attack_range=155.0)
    same = [
        {"dist": 60.0, "dx": 60.0},
        {"dist": 30.0, "dx": -20.0},
        {"dist": 300.0, "dx": -300.0},
    ]
    assert bot.rl_attack_face_direction(same, "strong_attack_hold") == -1
    assert bot.rl_attack_face_direction(same, "normal_attack_tap") == -1
    group = [
        {"dist": 50.0, "dx": -50.0},
        {"dist": 80.0, "dx": -100.0},
        {"dist": 40.0, "dx": 40.0},
    ]
    assert bot.rl_attack_face_direction(group, "group_attack_hold") == -1
    assert bot.rl_attack_face_direction([], "strong_attack_hold") == 0
    assert bot.rl_attack_face_direction(
        [{"dist": 5.0, "dx": 0.0}], "normal_attack_hold") == 0


def test_dry_potion_rest_suspends_rl_and_full_rest_finishes():
    events = []
    bot = object.__new__(run_bot.LiveBot)
    bot.dry_rest_mode = False
    bot.dry_rest_since = 0.0
    bot.potions_exhausted = True
    bot.potion_failures = 2
    bot.ctrl_down = False
    bot.skill_held = None
    bot.rl_session = SimpleNamespace(
        end_episode=lambda: events.append("rl_end"))
    bot.io = SimpleNamespace()
    bot.logs = []
    bot.log = bot.logs.append

    bot.begin_dry_rest(SimpleNamespace(hp=40), 100.0)
    assert bot.dry_rest_mode is True
    assert bot.dry_rest_since == 100.0
    assert events == ["rl_end"]
    assert any("RL combat suspended" in line for line in bot.logs)

    bot.finish_bottom_rest()
    assert bot.dry_rest_mode is False
    assert bot.potions_exhausted is False
    assert bot.dry_rest_complete(SimpleNamespace(hp=100, mp=100)) is True


def test_lie_detector_releases_rl_combat_before_raising(monkeypatch):
    events = []

    class FakeIO:
        def ensure_window_on_screen(self):
            return False

        def is_foreground(self):
            return True

        def capture(self, focus=False):
            return np.zeros((20, 30, 3), dtype=np.uint8)

    bot = object.__new__(run_bot.LiveBot)
    bot.io = FakeIO()
    bot.v = SimpleNamespace(is_lie_detector=lambda _image: True)
    bot.rl_session = SimpleNamespace(
        end_episode=lambda: events.append("rl_end"))
    bot.ctrl_down = False
    bot.skill_held = None
    bot.args = SimpleNamespace(auto_solve_lie=False)
    bot.stop_reason = ""
    bot.save_capture = lambda _img, _name: "evidence.png"
    bot.log = lambda _message: None
    monkeypatch.setattr(run_bot, "winsound", None)

    with pytest.raises(run_bot.LieDetectorDetected):
        bot.capture_checked()
    assert events == ["rl_end"]
