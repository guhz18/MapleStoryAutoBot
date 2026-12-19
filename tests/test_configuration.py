from pathlib import Path
from types import SimpleNamespace

import pytest
import cv2
import numpy as np

from bot.run_bot import LiveBot, classify_region, _hidden_map_title_visible


def test_livebot_missing_nameplate_fails_fast(tmp_path):
    args = SimpleNamespace(
        nameplate=str(tmp_path / "missing-nameplate.png"),
        lie_popup_template=str(tmp_path / "missing-popup.png"),
    )
    with pytest.raises(FileNotFoundError, match="nameplate"):
        LiveBot(args)


def test_spawn_portal_height_is_classified_as_top():
    # Regression: the old 120.0 boundary sent the startup spawn dot y≈119
    # into a channel reset, which can eject the character from the hidden map.
    assert classify_region((137.5, 119.0)) == "top"


def test_hidden_map_title_template_detection():
    root = Path(__file__).resolve().parent.parent
    template = cv2.imread(
        str(root / "bot" / "assets" / "maps" / "hidden_title.png"),
        cv2.IMREAD_COLOR,
    )
    assert template is not None
    frame_bgr = np.zeros((1152, 2049, 3), np.uint8)
    h, w = template.shape[:2]
    frame_bgr[68:68 + h, 74:74 + w] = template
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    assert _hidden_map_title_visible(frame_rgb)
    assert not _hidden_map_title_visible(
        np.zeros((1152, 2049, 3), np.uint8))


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
