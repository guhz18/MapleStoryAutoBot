from pathlib import Path
from types import SimpleNamespace

import pytest

from bot.run_bot import LiveBot


def test_livebot_missing_nameplate_fails_fast(tmp_path):
    args = SimpleNamespace(
        nameplate=str(tmp_path / "missing-nameplate.png"),
        lie_popup_template=str(tmp_path / "missing-popup.png"),
    )
    with pytest.raises(FileNotFoundError, match="nameplate"):
        LiveBot(args)


def test_oneclick_launcher_files_exist():
    root = Path(__file__).resolve().parent.parent
    assert (root / "StartBot.cmd").is_file()
    assert (root / "scripts" / "oneclick.ps1").is_file()


def test_control_room_files_exist():
    root = Path(__file__).resolve().parent.parent
    for relative in (
        "scripts/launch_panel.ps1",
        "tools/dashboard.py",
        "tools/panel_data.py",
        "bot/keybinds.py",
        "assets/app.ico",
        "docs/assets/dashboard-preview.png",
        "bot/tuning.py",
        "bot/chat_config.py",
        "bot/chat_assistant.py",
        "bot/capture_store.py",
        "bot/party_log.py",
        "docs/CHAT_ASSISTANT.md",
        "docs/RL_COMBAT.md",
        "requirements-rl.txt",
    ):
        assert (root / relative).is_file(), relative
