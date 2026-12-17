import json
import os

import pytest

from bot import keybinds
from bot import run_bot


class _FakeIO:
    def __init__(self):
        self.events = []

    def key_down(self, key):
        self.events.append(("down", key))

    def key_up(self, key):
        self.events.append(("up", key))

    def tap(self, key, duration=0.0, settle=0.0):
        self.events.append(("tap", key))

    def release_all_keys(self):
        self.events.append(("release_all", ""))


def _custom_bindings():
    return keybinds.validate_keybinds({
        "keys": {
            "left": "a", "right": "right", "up": "up", "down": "down",
            "jump": "space", "normal_attack": "f",
            "strong_attack": "x", "group_attack": "c",
            "hp_potion": "5", "mp_potion": "6", "pickup": "z", "sit": "=",
        },
        "buffs": [{"name": "技能", "key": "7", "interval": 15}],
    })


def test_keybind_defaults_and_buff_list():
    defaults = keybinds.default_values()
    assert defaults.key("left") == "left"
    assert defaults.key("normal_attack") == "ctrl"
    assert defaults.key("jump") == "alt"
    assert defaults.key("hp_potion") == "delete"
    assert defaults.key("pickup") == "z"
    assert defaults.buffs == (keybinds.BuffBinding("防御", "1", 240.0),)
    assert keybinds.normalize_key("F1") == "f1"
    with pytest.raises(keybinds.KeybindError):
        keybinds.normalize_key("f9")
    assert "defense_buff_interval" not in defaults.keys


def test_keybind_validation_rejects_conflicts_and_bad_periods():
    defaults = dict(keybinds.default_values().keys)
    with pytest.raises(keybinds.KeybindError):
        keybinds.validate_keybinds({
            "keys": {**defaults, "left": "x"},
            "buffs": [],
        })
    with pytest.raises(keybinds.KeybindError):
        keybinds.validate_keybinds({
            "keys": defaults,
            "buffs": [
                {"name": "甲", "key": "2", "interval": 1},
            ],
        })
    with pytest.raises(keybinds.KeybindError):
        keybinds.validate_keybinds({
            "keys": defaults,
            "buffs": [
                {"name": "甲", "key": "2", "interval": 30},
                {"name": "乙", "key": "2", "interval": 60},
            ],
        })
    with pytest.raises(keybinds.KeybindError):
        keybinds.validate_keybinds({
            "keys": {**defaults, "jump": "f9"},
            "buffs": [],
        })


def test_multiple_buffs_roundtrip_and_defaults_for_missing_file(tmp_path):
    bindings = _custom_bindings()
    path = tmp_path / "keybinds.json"
    keybinds.write_keybinds_file(path, bindings)
    loaded = keybinds.load_keybinds_file(path)
    assert loaded == bindings
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["buffs"] == [
        {"name": "技能", "key": "7", "interval": 15.0},
    ]

    fallback, error = keybinds.load_keybinds_or_default(
        tmp_path / "missing.json")
    assert fallback == keybinds.default_values()
    assert error == ""


def test_binding_io_translates_legacy_aliases_and_logical_names():
    io = _FakeIO()
    bound = keybinds.BindingIO(io, _custom_bindings())
    bound.tap("left")
    bound.tap("ctrl")
    bound.tap("normal_attack")
    bound.tap("alt")
    bound.tap("jump")
    bound.tap("delete")
    bound.tap("mp_potion")
    bound.tap("x")
    bound.tap("enter")
    assert io.events == [
        ("tap", "a"), ("tap", "f"), ("tap", "f"), ("tap", "space"),
        ("tap", "space"), ("tap", "5"), ("tap", "6"), ("tap", "x"),
        ("tap", "enter"),
    ]

    io.events.clear()
    bound.raw_tap("space")
    bound.raw_tap("7")
    assert io.events == [("tap", "space"), ("tap", "7")]

    io.events.clear()
    bound.release_all_keys()
    released = {event[1] for event in io.events if event[0] == "up"}
    assert {"a", "right", "up", "down", "space", "f", "x", "c",
            "5", "6", "z", "=", "7"} <= released
    assert io.events[-1] == ("release_all", "")


def test_buff_scheduler_mark_ignores_stale_binding():
    bindings = _custom_bindings()
    scheduler = keybinds.BuffScheduler(bindings, now=0.0)
    stale = keybinds.BuffBinding("另一个", "9", 30.0)
    scheduler.mark(stale, 5.0)
    assert [buff.name for buff in scheduler.due(0.0)] == ["技能"]


def test_apply_keybinds_releases_then_switches_outputs():
    old = keybinds.default_values()
    raw = _FakeIO()
    bot = object.__new__(run_bot.LiveBot)
    bot.io = keybinds.BindingIO(raw, old)
    bot.keybinds = old
    bot.buff_scheduler = keybinds.BuffScheduler(old, now=0.0)
    bot.buff_refreshes = 0
    bot.logs = []
    bot.log = bot.logs.append
    released = []
    bot.release_ctrl = lambda: released.append(True)

    new = _custom_bindings()
    bot.apply_keybinds(new)
    assert released == [True]
    assert bot.keybinds is new
    assert bot.io.bindings is new
    assert [buff.name for buff in bot.buff_scheduler.due(0.0)] == ["技能"]
    raw.events.clear()
    bot.io.tap("left")
    assert raw.events == [("tap", "a")]
    assert any("keybindings applied" in line for line in bot.logs)


def test_load_keybinds_applies_file_changes(tmp_path):
    path = tmp_path / "keybinds.json"
    old = keybinds.default_values()
    keybinds.write_keybinds_file(path, old)
    bot = object.__new__(run_bot.LiveBot)
    bot.keybinds_path = path
    bot._keybinds_mtime_ns = None
    bot._keybinds_error = ""
    bot.logs = []
    bot.log = bot.logs.append
    applied = []
    bot.apply_keybinds = lambda value: applied.append(value)

    bot.load_keybinds()
    assert applied == [old]
    bot.load_keybinds()
    assert applied == [old]

    new = _custom_bindings()
    keybinds.write_keybinds_file(path, new)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    bot.load_keybinds()
    assert applied[-1] == new
    assert bot._keybinds_error == ""
