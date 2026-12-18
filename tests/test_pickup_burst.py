"""Auto pickup must send a short series of Z taps, not a single tap."""
import random
import time
from types import SimpleNamespace

from bot.policy import Action
from bot.run_bot import LiveBot


class _FakeIO:
    def __init__(self):
        self.taps = []

    def tap(self, key, duration=0.06, settle=0.0):
        self.taps.append((key, duration, settle))


class _ProbeBot(LiveBot):
    def __init__(self):
        self.sitting = False
        self.args = SimpleNamespace(hold_skills=False, humanize=True,
                                    pickup_burst=6, pickup_interval=0.45)
        self.io = _FakeIO()
        self.rng = random.Random(1234)
        self.pickups = 0
        self.pickup_taps = 0
        self.next_pickup_at = 0.0
        self.logs = []

    def release_ctrl(self, **_kwargs):
        pass

    def log(self, message):
        self.logs.append(message)


def test_pickup_executes_burst_of_short_z_taps():
    bot = _ProbeBot()
    now = time.time()
    bot.execute(Action("pickup", reason="test"), None, now)
    assert len(bot.io.taps) == 6
    assert all(key == "z" for key, _duration, _settle in bot.io.taps)
    assert all(duration < 0.08 for _key, duration, _settle in bot.io.taps)
    assert bot.pickups == 1
    assert bot.pickup_taps == 6
    assert bot.next_pickup_at > now
    assert "6 short Z taps" in bot.logs[-1]
