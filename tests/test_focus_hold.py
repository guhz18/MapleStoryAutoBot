from types import SimpleNamespace

from bot import run_bot


class _FakeIO:
    def __init__(self):
        self.foreground_calls = 0
        self.focus_calls = 0
        self.capture_calls = 0

    def is_foreground(self):
        self.foreground_calls += 1
        return self.foreground_calls > 1

    def focus(self, settle=0.0):
        self.focus_calls += 1

    def capture(self, focus=False):
        self.capture_calls += 1
        return object()


def _fake_bot(io):
    bot = object.__new__(run_bot.LiveBot)
    bot.io = io
    bot.v = SimpleNamespace(is_lie_detector=lambda image: False)
    bot.logs = []
    bot.log = bot.logs.append
    bot.release_ctrl = lambda: None
    return bot


def test_open_control_panel_suppresses_auto_refocus(monkeypatch):
    monkeypatch.setattr(run_bot, "control_panel_open", lambda: True)
    io = _FakeIO()
    bot = _fake_bot(io)
    bot.capture_checked()
    assert io.focus_calls == 0
    assert any("control panel is open" in line for line in bot.logs)


def test_closed_control_panel_keeps_normal_refocus(monkeypatch):
    monkeypatch.setattr(run_bot, "control_panel_open", lambda: False)
    io = _FakeIO()
    bot = _fake_bot(io)
    bot.capture_checked()
    assert io.focus_calls == 1
    assert any("pausing input until restored" in line for line in bot.logs)
