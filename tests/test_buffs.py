from types import SimpleNamespace

from bot import keybinds, run_bot


def _bindings(buffs):
    defaults = dict(keybinds.default_values().keys)
    return keybinds.validate_keybinds({"keys": defaults, "buffs": buffs})


def test_buff_scheduler_keeps_independent_periods():
    bindings = _bindings([
        {"name": "甲", "key": "2", "interval": 30},
        {"name": "乙", "key": "3", "interval": 60},
    ])
    scheduler = keybinds.BuffScheduler(bindings, now=0.0)
    assert [buff.name for buff in scheduler.due(0.0)] == ["甲", "乙"]
    scheduler.mark(bindings.buffs[0], 100.0)
    scheduler.mark(bindings.buffs[1], 100.0)
    assert scheduler.due(129.9) == ()
    assert [buff.name for buff in scheduler.due(130.0)] == ["甲"]
    assert [buff.name for buff in scheduler.due(159.9)] == ["甲"]
    assert [buff.name for buff in scheduler.due(160.0)] == ["甲", "乙"]


def test_buff_scheduler_sync_preserves_unchanged_due_times():
    old = _bindings([
        {"name": "甲", "key": "2", "interval": 30},
        {"name": "乙", "key": "3", "interval": 60},
    ])
    scheduler = keybinds.BuffScheduler(old, now=0.0)
    scheduler.mark(old.buffs[0], 100.0)
    new = _bindings([
        {"name": "甲", "key": "2", "interval": 30},
        {"name": "乙", "key": "3", "interval": 60},
        {"name": "丙", "key": "4", "interval": 90},
    ])
    scheduler.sync(new, now=110.0)
    assert [buff.name for buff in scheduler.due(129.9)] == ["乙", "丙"]
    assert [buff.name for buff in scheduler.due(130.0)] == ["甲", "乙", "丙"]


def test_refresh_due_buffs_is_safety_layer_and_skips_resting():
    class FakeIO:
        def __init__(self):
            self.taps = []
            self.foreground = True

        def ensure_foreground(self, timeout=0.0):
            return self.foreground

        def raw_tap(self, key, duration=0.0, settle=0.0):
            self.taps.append(key)

    bindings = _bindings([
        {"name": "甲", "key": "2", "interval": 30},
        {"name": "乙", "key": "3", "interval": 60},
    ])
    bot = object.__new__(run_bot.LiveBot)
    bot.sitting = False
    bot.dry_rest_mode = False
    bot.io = FakeIO()
    bot.buff_scheduler = keybinds.BuffScheduler(bindings, now=0.0)
    bot.buff_refreshes = 0
    bot.jitter = lambda *args, **kwargs: 0.0
    bot.logs = []
    bot.log = bot.logs.append
    obs = SimpleNamespace(player=(1.0, 1.0))

    bot.refresh_due_buffs(obs, 1.0)
    assert bot.io.taps == ["2", "3"]
    assert bot.buff_refreshes == 2
    assert any("buffs refreshed" in line for line in bot.logs)
    bot.refresh_due_buffs(obs, 2.0)
    assert bot.io.taps == ["2", "3"]

    bot.buff_scheduler.mark(bindings.buffs[0], 100.0)
    bot.buff_scheduler.mark(bindings.buffs[1], 100.0)
    bot.sitting = True
    bot.refresh_due_buffs(obs, 200.0)
    assert bot.io.taps == ["2", "3"]
    bot.sitting = False
    bot.dry_rest_mode = True
    bot.refresh_due_buffs(obs, 200.0)
    assert bot.io.taps == ["2", "3"]
    bot.dry_rest_mode = False
    bot.io.foreground = False
    bot.refresh_due_buffs(obs, 200.0)
    assert bot.io.taps == ["2", "3"]
