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
        "pickup", "pickup_burst",
        "left_jump", "right_jump", "jump_up",
        "left_jump_up", "right_jump_up",
        "left_jump_normal_attack", "right_jump_normal_attack",
        "left_jump_strong_attack", "right_jump_strong_attack",
        "left_jump_group_attack", "right_jump_group_attack",
        "pickup_while_moving", "pickup_burst_while_moving",
    }
    for name in ("drop", "drink_hp", "drink_mp", "sit", "stand",
                 "buff_defense", "loot_sweep"):
        assert name not in ACTION_NAMES


def test_safety_actions_include_potions_rest_and_evade_not_pickup():
    assert {
        "drink_hp", "drink_mp", "sit", "stand", "wait", "evade",
    } <= run_bot.RL_LEGACY_SAFETY_ACTIONS
    assert "pickup" not in run_bot.RL_LEGACY_SAFETY_ACTIONS


def test_ground_rope_cling_is_distinguished_from_the_third_floor():
    assert run_bot.on_ground_rope((109.04, 179.19)) is True
    assert run_bot.on_ground_rope((109.0, 185.5)) is True
    assert run_bot.on_ground_rope((113.5, 173.0)) is False
    assert run_bot.on_ground_rope((109.0, 195.5)) is False
    assert run_bot.classify_hunting_floor(179.19) == "third"


def test_screen_state_prefers_the_better_warning_success_match(monkeypatch):
    image = np.full((768, 1366, 3), 90, dtype=np.uint8)
    fake_io = SimpleNamespace(
        ensure_window_on_screen=lambda: False,
        capture=lambda **_kwargs: image,
    )
    bot = SimpleNamespace(
        io=fake_io,
        v=SimpleNamespace(is_lie_detector=lambda _frame: False),
        log=lambda _message: None,
    )
    monkeypatch.setattr(run_bot, "minigame_box_visible", lambda _frame: False)
    monkeypatch.setattr(run_bot, "success_dialog_click_point",
                        lambda _frame: (798.0, 442.0, 0.866))
    monkeypatch.setattr(run_bot, "warning_dialog_point",
                        lambda _frame: (801.0, 441.0, 0.938))
    assert run_bot._screen_state(bot) == "warning"

    monkeypatch.setattr(run_bot, "success_dialog_click_point",
                        lambda _frame: (752.0, 428.0, 0.99))
    monkeypatch.setattr(run_bot, "warning_dialog_point",
                        lambda _frame: (755.0, 427.0, 0.80))
    assert run_bot._screen_state(bot) == "success"


def test_screen_state_accepts_a_readable_hud_without_a_player_dot(monkeypatch):
    image = np.full((768, 1366, 3), 90, dtype=np.uint8)
    fake_io = SimpleNamespace(
        ensure_window_on_screen=lambda: False,
        capture=lambda **_kwargs: image,
    )
    bot = SimpleNamespace(
        io=fake_io,
        v=SimpleNamespace(is_lie_detector=lambda _frame: False),
        log=lambda _message: None,
    )
    monkeypatch.setattr(run_bot, "minigame_box_visible", lambda _frame: False)
    monkeypatch.setattr(run_bot, "success_dialog_click_point",
                        lambda _frame: None)
    monkeypatch.setattr(run_bot, "warning_dialog_point",
                        lambda _frame: None)
    monkeypatch.setattr(run_bot, "read_hud",
                        lambda _frame: (100, 50, 10.0))
    assert run_bot._screen_state(bot) == "normal"


def test_lie_recovery_clicks_success_dialog_then_routes(monkeypatch):
    states = iter(["success", "normal"])
    clicks = []
    bot = SimpleNamespace(log=lambda _message: None)
    monkeypatch.setattr(run_bot, "_screen_state",
                        lambda _bot: next(states))
    monkeypatch.setattr(run_bot, "_click_lie_success_dialog",
                        lambda _bot: clicks.append(True) or True)
    monkeypatch.setattr(run_bot, "_recover_hidden_map", lambda _bot: True)
    monkeypatch.setattr(run_bot.time, "sleep", lambda _seconds: None)
    assert run_bot._recover_after_lie_failure(bot) == "recovered"
    assert clicks


def test_rl_mode_disables_legacy_pickup_heuristics():
    bot = object.__new__(run_bot.LiveBot)
    bot.args = SimpleNamespace(auto_pickup=True)
    bot.rl_session = object()
    obs = SimpleNamespace(player=(10.0, 20.0), hp=100)
    action = SimpleNamespace(kind="patrol")
    assert bot.loot_opportunity(obs, action, [], 10.0) is False
    assert bot.loot_sweep_due(10.0, player_visible=True,
                              region="third", hp=100) is False


def test_rl_mode_disables_legacy_z_taps_even_from_traversal_helpers():
    bot = object.__new__(run_bot.LiveBot)
    events = []
    bot.rl_session = object()
    bot.io = SimpleNamespace(tap=lambda *args, **kwargs: events.append((args, kwargs)))
    bot.tap_pickup(6)
    assert events == []


def test_rl_potion_safety_pauses_episode_without_ending_it():
    events = []
    session = SimpleNamespace(
        pending=None,
        release=lambda: events.append("release"),
    )
    bot = object.__new__(run_bot.LiveBot)
    bot.rl_session = session
    bot.rl_end_episode = lambda: events.append("end")
    bot.prepare_rl_for_safety("drink_mp")
    assert events == ["release"]
    session.pending = object()
    bot.prepare_rl_for_safety("drink_hp")
    assert events == ["release", "end"]
    bot.prepare_rl_for_safety("wait")
    assert events == ["release", "end", "end"]


def test_release_ctrl_can_release_legacy_keys_without_ending_rl():
    events = []
    bot = object.__new__(run_bot.LiveBot)
    bot.release_ctrl_only = lambda: events.append("ctrl")
    bot.release_skill = lambda: events.append("skill")
    bot.rl_end_episode = lambda: events.append("end")
    bot.release_ctrl(end_rl=False)
    assert events == ["ctrl", "skill"]
    bot.release_ctrl()
    assert events == ["ctrl", "skill", "ctrl", "skill", "end"]


def test_rl_occlusion_fallback_uses_recent_stable_player():
    bot = object.__new__(run_bot.LiveBot)
    bot.args = SimpleNamespace(rl_occlusion_grace=2.5)
    bot.last_player_xy = (100.0, 200.0)
    bot.last_player_at = 10.0
    bot.last_player_dot = (50.0, 25.0)
    hidden = SimpleNamespace(player=None, dot=(51.0, 25.0))
    assert bot.rl_fallback_player(hidden, 11.0) == (100.0, 200.0)
    assert bot.rl_fallback_player(hidden, 13.0) is None
    moved = SimpleNamespace(player=None, dot=(60.0, 25.0))
    assert bot.rl_fallback_player(moved, 11.0) is None
    visible = SimpleNamespace(player=(1.0, 2.0), dot=(50.0, 25.0))
    assert bot.rl_fallback_player(visible, 11.0) is None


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
