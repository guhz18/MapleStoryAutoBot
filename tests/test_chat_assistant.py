import json
import os
import threading
import time

import pytest
from PIL import Image, ImageDraw

from bot import chat_assistant as ca
from bot import chat_config, winio
from bot import run_bot
from bot.party_log import PartyAcceptLog


def test_parse_normal_chat_line():
    assert ca.parse_chat_line("桔子儿：点加错了贼难受") == ("桔子儿", "点加错了贼难受")
    assert ca.parse_chat_line("OpenAITibo : hi there") == ("OpenAITibo", "hi there")
    assert ca.parse_chat_line("【冒险岛】怀旧服帮助|请定期更换密码") is None
    assert ca.parse_chat_line("没有冒号") is None
    assert ca.parse_chat_line("系统 : 任务完成") is None


def test_sanitize_reply_is_bounded_and_clean():
    text = ca.sanitize_reply("“你好”\nhttps://example.invalid", 100)
    assert text == "你好"
    assert "\n" not in text
    long = ca.sanitize_reply("好" * 300)
    assert len(long) == ca.MAX_REPLY_CHARS == 100
    assert ca.sanitize_reply("好" * 300, 5) == "好好好好好"
    assert ca.sanitize_reply(None) == ""


def test_same_name_tolerates_ocr_lookalikes():
    assert ca.same_name("OpenAITibo", "OpenAlTibo")
    assert not ca.same_name("OpenAITibo", "Different")
    assert ca.same_name("桔子儿", "桔子儿")


def _chars(text, x, y, step=24):
    return [
        ca.OcrWord(ch, x + i * step, y, x + i * step + 22, y + 18)
        for i, ch in enumerate(text)
    ]


def test_find_party_accept_button():
    words = (
        _chars("张三邀请你加入队伍", 500, 450)
        + _chars("确定取消", 700, 540)
    )
    point = ca.find_party_accept_button(words)
    assert point is not None
    assert abs(point[0] - 724) <= 15
    assert abs(point[1] - 549) <= 3

    guild = _chars("李四邀请你加入家族", 500, 450) + _chars("确定取消", 700, 540)
    assert ca.find_party_accept_button(guild) is None
    friend_party = (_chars("好友张三邀请你加入队伍", 500, 450)
                    + _chars("确定取消", 700, 540))
    assert ca.find_party_accept_button(friend_party) is not None
    assert ca.find_party_accept_button(_chars("确定取消", 700, 540)) is None

    # A chat-bar line alone is not a dialog; it needs a confirm + cancel pair.
    chat_only = _chars("队伍邀请", 100, 1050, 16) + _chars("确定", 250, 1050, 16)
    assert ca.find_party_accept_button(chat_only) is None
    chat_pair = chat_only + _chars("取消", 310, 1050, 16)
    assert ca.find_party_accept_button(chat_pair) is not None


class _Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return self.data


def test_deepseek_request_is_bounded_and_key_stays_in_header():
    seen = {}

    def opener(request, timeout=0):
        seen["request"] = request
        seen["timeout"] = timeout
        payload = {
            "choices": [{
                "message": {"content": "“好”" + "啊" * 300},
            }]
        }
        return _Response(json.dumps(payload).encode("utf-8"))

    reply = ca.request_deepseek_reply(
        "sk-secret-unit-test", "桔子儿", "在吗",
        opener=opener, endpoint="https://example.invalid/chat", timeout=3.0,
    )
    assert len(reply) == 100
    request = seen["request"]
    assert request.get_header("Authorization") == "Bearer sk-secret-unit-test"
    assert seen["timeout"] == 3.0
    body = json.loads(request.data.decode("utf-8"))
    assert body["model"] == ca.DEEPSEEK_MODEL
    assert body["max_tokens"] == ca.API_MAX_TOKENS
    assert body["stream"] is False
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["role"] == "user"
    assert "在吗" in body["messages"][1]["content"]
    assert "sk-secret-unit-test" not in request.data.decode("utf-8")


def test_deepseek_network_error_is_safe():
    def opener(request, timeout=0):
        raise OSError("network down")

    with pytest.raises(ca.ChatApiError) as exc_info:
        ca.request_deepseek_reply(
            "sk-secret", "x", "y", opener=opener, endpoint="https://example.invalid/chat"
        )
    assert "sk-secret" not in str(exc_info.value)


def test_type_text_sends_utf16_code_units():
    io = object.__new__(winio.GameIO)
    units = []
    io._unicode_key_event = lambda code_unit, up=False: units.append((code_unit, up))
    io.type_text("你😀", char_delay=0)
    assert [unit for unit, up in units if not up] == [0x4F60, 0xD83D, 0xDE00]
    assert [unit for unit, up in units if up] == [0x4F60, 0xD83D, 0xDE00]
    assert units[0] == (0x4F60, False)
    assert units[1] == (0x4F60, True)


def _normal_chat_image(variant=0):
    image = Image.new("RGB", (2049, 1152), (35, 35, 35))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 1044, 1000, 1081), fill=(127, 127, 127))
    for i in range(28):
        draw.rectangle((10 + i * 9, 1053, 16 + i * 9, 1074), fill=(255, 153, 204))
    draw.rectangle((900 + variant * 3, 1048, 906 + variant * 3, 1052), fill=(255, 153, 204))
    return image


class _FakeRapid:
    def __init__(self, text):
        self.text = text

    def __call__(self, image, **kwargs):
        return [[self.text, 0.99]], []


def test_scan_chat_baseline_dedupe_and_own_name():
    logs = []
    assistant = ca.ChatAssistant(None, None, logs.append)
    fake = _FakeRapid("桔子儿：在吗")
    assistant._rapid_engine = fake
    assistant._own_name = "OpenAITibo"
    cfg = {"auto_reply": True, "api_key": "sk-test", "accept_party": False}

    assistant._scan_chat(_normal_chat_image(0), 1000.0, cfg)
    assert assistant._inbox.qsize() == 0  # startup baseline

    assistant._scan_chat(_normal_chat_image(1), 1001.0, cfg)
    assert assistant._inbox.qsize() == 0  # same text, different frame hash

    fake.text = "桔子儿：打章鱼"
    assistant._scan_chat(_normal_chat_image(2), 1002.0, cfg)
    assert assistant._inbox.qsize() == 1

    fake.text = "OpenAITibo：在挂机"
    assistant._scan_chat(_normal_chat_image(3), 1003.0, cfg)
    assert assistant._inbox.qsize() == 1

    event = assistant._inbox.get_nowait()
    assert event.speaker == "桔子儿"
    assert event.message == "打章鱼"
    assert any("nearby chat from 桔子儿" in line for line in logs)


def test_chat_settings_reload_does_not_log_key(tmp_path):
    path = tmp_path / "chat_settings.json"
    secret = "sk-local-secret-unit-test"
    chat_config.write_chat_settings(path, {"api_key": secret})
    logs = []
    assistant = ca.ChatAssistant(path, None, logs.append)
    assert assistant._config["api_key"] == secret
    assert any("chat settings applied" in line for line in logs)
    assert all(secret not in line for line in logs)

    chat_config.write_chat_settings(path, {"api_key": "", "accept_party": False})
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert assistant.refresh()
    assert assistant._config["api_key"] == ""
    assert assistant._config["accept_party"] is False
    assert all(secret not in line for line in logs)


class _FakeIo:
    def __init__(self):
        self.events = []
        self.client = (0, 0, 2049, 1152)

    def ensure_foreground(self, timeout=0.0):
        return True

    def update_rect(self):
        pass

    def tap(self, key, duration=0.0, settle=0.0):
        self.events.append(("tap", key))

    def type_text(self, text, char_delay=0.0):
        self.events.append(("type", text))

    def click_client(self, x, y, settle=0.1):
        self.events.append(("click", x, y))


def test_send_chat_reply_sequence(monkeypatch, tmp_path):
    bot = object.__new__(run_bot.LiveBot)
    bot.io = _FakeIo()
    log_path = tmp_path / "chat_history.log"
    bot.chat = ca.ChatAssistant(
        None, None, lambda _message: None, chat_log_path=log_path)
    bot.jitter = lambda value, spread=0.2, lo=0.0: value
    logs = []
    bot.log = logs.append
    now = time.time()
    bot.chat._pending_reply = ca.PendingReply(
        text="在", speaker="桔子儿", created=now, expires=now + 30.0
    )
    monkeypatch.setattr(run_bot.time, "sleep", lambda seconds: None)

    bot.send_chat_reply()

    assert [event for event in bot.io.events if event[0] == "tap"] == [
        ("tap", "enter"), ("tap", "enter")
    ]
    assert ("type", "在") in bot.io.events
    assert any("chat reply sent to 桔子儿" in line for line in logs)
    content = log_path.read_text(encoding="utf-8")
    assert "[CHAT_SENT]" in content
    assert 'speaker="桔子儿"' in content


def test_accept_party_invite_clicks_ocr_point(monkeypatch, tmp_path):
    bot = object.__new__(run_bot.LiveBot)
    bot.io = _FakeIo()
    bot.chat = ca.ChatAssistant(None, None, lambda _message: None)
    party_log = PartyAcceptLog(tmp_path / "party_accepts.log")
    bot.party_accept_log = party_log
    bot.jitter = lambda value, spread=0.2, lo=0.0: value
    logs = []
    bot.log = logs.append
    now = time.time()
    bot.chat._party_click = ca.PartyClick(
        x=812.0, y=623.0, created=now, expires=now + 30.0
    )
    monkeypatch.setattr(run_bot.time, "sleep", lambda seconds: None)

    bot.accept_party_invite()

    assert ("click", 812, 623) in bot.io.events
    assert any("party invite accepted" in line for line in logs)
    content = party_log.path.read_text(encoding="utf-8")
    assert "[AUTO_PARTY_ACCEPT]" in content
    assert "count=1" in content
    assert "click=812,623" in content
    assert party_log.count == 1


def test_responder_logs_api_dialogue(monkeypatch, tmp_path):
    log_path = tmp_path / "chat_history.log"
    assistant = ca.ChatAssistant(
        None, None, lambda _message: None, chat_log_path=log_path)
    assistant._config = {
        "api_key": "sk-secret-log-test",
        "auto_reply": True,
        "accept_party": False,
    }
    monkeypatch.setattr(
        ca, "request_deepseek_reply",
        lambda key, speaker, message: "在的",
    )
    thread = threading.Thread(target=assistant._responder_loop, daemon=True)
    thread.start()
    assistant._inbox.put(ca.ChatMessage(
        speaker="桔子儿", message="在吗", created=time.time()))
    try:
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with assistant._lock:
                if assistant._pending_reply is not None:
                    break
            time.sleep(0.02)
        assert assistant._pending_reply is not None
    finally:
        assistant._stop.set()
        thread.join(1.0)
    assistant.log_reply_sent("桔子儿", "在的")

    content = log_path.read_text(encoding="utf-8")
    assert "[CHAT_API]" in content
    assert 'message="在吗"' in content
    assert 'reply="在的"' in content
    assert 'status="ok"' in content
    assert "[CHAT_SENT]" in content
    assert "sk-secret-log-test" not in content
