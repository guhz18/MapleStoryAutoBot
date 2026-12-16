from types import SimpleNamespace

from bot import run_bot
from bot.policy import Action


def test_hp_probe_due_requires_rest_state_and_timer(monkeypatch, tmp_path):
    monkeypatch.setattr(run_bot, "FORCE_DRY_FILE", tmp_path / "FORCE_DRY")
    bot = object.__new__(run_bot.LiveBot)
    bot.args = SimpleNamespace(dry=False)
    bot.dry_rest_mode = True
    bot.sitting = True
    bot.potions_exhausted = True
    bot.next_hp_probe_at = 100.0
    bot.model = SimpleNamespace(hp_resume_threshold=90)
    obs = SimpleNamespace(hp=80)

    assert bot.hp_probe_due(obs, 99.0) is False
    assert bot.hp_probe_due(obs, 100.0) is True
    obs.hp = 90
    assert bot.hp_probe_due(obs, 100.0) is False
    obs.hp = 80
    bot.sitting = False
    assert bot.hp_probe_due(obs, 100.0) is False
    bot.sitting = True
    bot.args.dry = True
    assert bot.hp_probe_due(obs, 100.0) is False
    bot.args.dry = False
    bot.potions_exhausted = False
    assert bot.hp_probe_due(obs, 100.0) is False
    bot.potions_exhausted = True
    (tmp_path / "FORCE_DRY").write_text("", encoding="utf-8")
    assert bot.hp_probe_due(obs, 100.0) is False


def test_drop_through_platform_holds_down_and_taps_alt(monkeypatch):
    events = []

    class FakeIO:
        def key_down(self, key):
            events.append(("down", key))

        def tap(self, key, duration=0.0, settle=0.0):
            events.append(("tap", key))

        def key_up(self, key):
            events.append(("up", key))

    monkeypatch.setattr(run_bot.time, "sleep", lambda seconds: None)
    bot = object.__new__(run_bot.LiveBot)
    bot.io = FakeIO()
    bot.release_ctrl = lambda: None
    bot.drop_through_platform()
    assert events == [("down", "down"), ("tap", "alt"), ("up", "down")]


def test_ground_rope_alignment_moves_toward_the_working_x():
    right = run_bot.ground_rope_tap(107.54)
    assert right is not None
    assert right[0] == "right"
    left = run_bot.ground_rope_tap(110.45)
    assert left is not None
    assert left[0] == "left"
    assert run_bot.ground_rope_tap(109.0) is None
    assert run_bot.ground_rope_tap(108.88) is None


def test_successful_hp_probe_clears_exhaustion(monkeypatch):
    tapped = []

    class FakeIO:
        def ensure_foreground(self, timeout=0.0):
            return True

        def tap(self, key, duration=0.0, settle=0.0):
            tapped.append(key)

    bot = object.__new__(run_bot.LiveBot)
    bot.sitting = False
    bot.io = FakeIO()
    bot.release_ctrl = lambda: None
    bot.jitter = lambda *args, **kwargs: 0.0
    bot.logs = []
    bot.log = bot.logs.append
    bot.model = SimpleNamespace(hp_potion_threshold=70)
    bot.next_hp_potion_at = 0.0
    bot.potions_used = 0
    bot.potion_failures = 3
    bot.last_hp = 50
    bot.potions_exhausted = True
    bot.next_hp_probe_at = 1000.0
    bot.last_obs = None
    bot.observe_hud = lambda: (None, 50, 80, 0.0)
    bot.observe = lambda: (
        None,
        SimpleNamespace(hp=72, mp=80, exp=0.0, dot=(100.0, 174.0),
                        player=(1000.0, 574.0), monsters=[]),
    )
    monkeypatch.setattr(run_bot.time, "sleep", lambda seconds: None)

    result = bot.execute(Action("drink_hp"), SimpleNamespace(), 100.0)

    assert result.hp == 72
    assert bot.potions_exhausted is False
    assert bot.potions_used == 1
    assert bot.potion_failures == 0
    assert bot.next_hp_probe_at == 0.0
    assert tapped == ["delete"]
    assert any("potions are available again" in line for line in bot.logs)
