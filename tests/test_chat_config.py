import json
import os

import pytest

from bot import chat_config


def test_chat_settings_defaults():
    values = chat_config.validate_chat_settings()
    assert values == {"api_key": "", "auto_reply": True, "accept_party": True}


def test_chat_settings_validation():
    values = chat_config.validate_chat_settings(
        {"api_key": "  sk-test  ", "auto_reply": False, "accept_party": False}
    )
    assert values["api_key"] == "sk-test"
    assert values["auto_reply"] is False
    assert values["accept_party"] is False
    defaults = chat_config.validate_chat_settings({"api_key": "sk-test"})
    assert defaults["auto_reply"] is True
    assert defaults["accept_party"] is True
    with pytest.raises(chat_config.ChatSettingsError):
        chat_config.validate_chat_settings({"auto_reply": "yes"})
    with pytest.raises(chat_config.ChatSettingsError):
        chat_config.validate_chat_settings({"api_key": "has whitespace"})


def test_chat_settings_file_roundtrip(tmp_path):
    path = tmp_path / "chat_settings.json"
    values = chat_config.validate_chat_settings(
        {"api_key": "sk-local-secret", "auto_reply": True, "accept_party": False}
    )
    written = chat_config.write_chat_settings(path, values)
    assert written == values
    assert chat_config.load_chat_settings(path) == values
    assert not (tmp_path / "chat_settings.json.tmp").exists()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == chat_config.CHAT_SETTINGS_VERSION
    assert raw["accept_party"] is False

    path.write_text('{"api_key": "sk-partial"}', encoding="utf-8")
    loaded = chat_config.load_chat_settings(path)
    assert loaded["api_key"] == "sk-partial"
    assert loaded["auto_reply"] is True
    assert loaded["accept_party"] is True


def test_chat_settings_controller_args():
    args = chat_config.controller_args()
    assert args[0] == "--chat-settings"
    assert args[1].endswith("chat_settings.json")
