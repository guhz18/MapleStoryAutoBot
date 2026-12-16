"""Local chat-assistant settings shared by the panel and the controller.

The API key is intentionally kept out of git and out of the release archive.
It lives in the ignored ``bot/chat_settings.json`` file written by the panel.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

CHAT_SETTINGS_FILE = Path(__file__).resolve().parent / "chat_settings.json"
CHAT_SETTINGS_VERSION = 1

DEFAULT_CHAT_SETTINGS = {
    "api_key": "",
    "auto_reply": True,
    "accept_party": True,
}


class ChatSettingsError(ValueError):
    """A chat setting is missing, malformed, or unsafe."""


def validate_chat_settings(raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a complete or partial mapping and fill missing keys with defaults."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ChatSettingsError("聊天设置必须是对象")

    api_key = raw.get("api_key", DEFAULT_CHAT_SETTINGS["api_key"])
    if not isinstance(api_key, str):
        raise ChatSettingsError("API 密钥必须是文本")
    api_key = api_key.strip()
    if len(api_key) > 256:
        raise ChatSettingsError("API 密钥过长")
    if any(char.isspace() for char in api_key):
        raise ChatSettingsError("API 密钥不能包含空白字符")

    result: dict[str, Any] = {"api_key": api_key}
    for key in ("auto_reply", "accept_party"):
        value = raw.get(key, DEFAULT_CHAT_SETTINGS[key])
        if not isinstance(value, bool):
            raise ChatSettingsError(f"{key} 必须是布尔值")
        result[key] = value
    return result


def load_chat_settings(path: str | os.PathLike) -> dict[str, Any]:
    """Read chat settings; missing keys fall back to defaults."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ChatSettingsError("聊天设置文件不是有效 JSON") from exc
    except UnicodeError as exc:
        raise ChatSettingsError("聊天设置文件不是 UTF-8 文本") from exc
    if not isinstance(raw, dict):
        raise ChatSettingsError("聊天设置文件格式不正确")
    return validate_chat_settings(raw)


def write_chat_settings(path: str | os.PathLike,
                        values: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically persist validated chat settings (including the local API key)."""
    full = validate_chat_settings(values)
    payload = {"version": CHAT_SETTINGS_VERSION, **full}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    try:
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
    return full


def controller_args() -> list[str]:
    """Arguments that let the panel's controller follow chat settings live."""
    return ["--chat-settings", str(CHAT_SETTINGS_FILE)]
