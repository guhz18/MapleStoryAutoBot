from types import SimpleNamespace

from bot import run_bot


def test_bottom_rest_requires_full_hp_and_mp():
    bot = object.__new__(run_bot.LiveBot)
    assert bot.dry_rest_complete(SimpleNamespace(hp=100, mp=100)) is True
    assert bot.dry_rest_complete(SimpleNamespace(hp=100, mp=99)) is False
    assert bot.dry_rest_complete(SimpleNamespace(hp=99, mp=100)) is False


def test_finish_bottom_rest_reenables_potions():
    bot = object.__new__(run_bot.LiveBot)
    bot.dry_rest_mode = True
    bot.potions_exhausted = True
    bot.potion_failures = 3
    logs = []
    bot.log = logs.append

    bot.finish_bottom_rest()

    assert bot.dry_rest_mode is False
    assert bot.potions_exhausted is False
    assert bot.potion_failures == 0
    assert any("HP potion attempts re-enabled" in line for line in logs)
    assert any("HP and MP full" in line for line in logs)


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
