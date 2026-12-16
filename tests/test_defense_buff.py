import time
from types import SimpleNamespace

from bot import run_bot
from bot.policy import Action


def test_defense_buff_due_respects_state_and_timer():
    bot = object.__new__(run_bot.LiveBot)
    bot.dry_rest_mode = False
    bot.sitting = False
    bot.next_defense_buff_at = 100.0

    assert bot.defense_buff_due(99.9) is False
    assert bot.defense_buff_due(100.0) is True
    assert bot.defense_buff_due(100.0, player_visible=False) is False
    bot.sitting = True
    assert bot.defense_buff_due(100.0) is False
    bot.sitting = False
    bot.dry_rest_mode = True
    assert bot.defense_buff_due(100.0) is False


def test_defense_buff_taps_one_and_schedules_four_minutes():
    tapped = []
    released = []

    class FakeIO:
        def tap(self, key, duration=0.0, settle=0.0):
            tapped.append(key)

    bot = object.__new__(run_bot.LiveBot)
    bot.sitting = False
    bot.io = FakeIO()
    bot.release_ctrl = lambda: released.append(True)
    bot.jitter = lambda *args, **kwargs: 0.0
    bot.logs = []
    bot.log = bot.logs.append
    bot.next_defense_buff_at = 0.0
    bot.defense_buff_interval = 240.0

    before = time.time()
    bot.execute(Action("buff_defense"), SimpleNamespace(), before)
    after = time.time()

    assert tapped == ["1"]
    assert released
    assert before + 240.0 <= bot.next_defense_buff_at <= after + 240.0
    assert any("defense buff" in line for line in bot.logs)
