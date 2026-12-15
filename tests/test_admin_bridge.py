"""Security checks for the localhost-only elevated job bridge."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from bot import admin_bridge


def test_bridge_only_allows_the_bot_entrypoint(monkeypatch):
    monkeypatch.delenv("MAPLE_BRIDGE_DEV", raising=False)
    allowed = admin_bridge.allowed_script("bot/run_bot.py")
    assert allowed.name == "run_bot.py"
    with pytest.raises(ValueError):
        admin_bridge.allowed_script("tests/test_policy_skills.py")
    with pytest.raises(ValueError):
        admin_bridge.allowed_script("bot/admin_bridge.py")


def test_bridge_ping_does_not_disclose_token():
    server = ThreadingHTTPServer(("127.0.0.1", 0), admin_bridge.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base + "/ping", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload.get("ok") is True
        assert "token" not in payload

        # The RPC endpoint still requires the token.
        request = urllib.request.Request(
            base + "/rpc",
            data=b'{"cmd":"ping"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(request, timeout=3)
        assert exc.value.code == 403

        request = urllib.request.Request(
            base + "/rpc",
            data=b'{"cmd":"ping"}',
            headers={"Content-Type": "application/json",
                     "X-Token": admin_bridge.TOKEN},
            method="POST",
        )
        with opener.open(request, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload.get("ok") is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
