from datetime import datetime

from bot.party_log import PartyAcceptLog


def test_party_log_records_timestamp_and_restores_count(tmp_path):
    path = tmp_path / "party_accepts.log"
    first = PartyAcceptLog(path)
    when = datetime(2026, 12, 16, 21, 0, 0)
    assert first.record((812, 623), now=when) == 1

    second = PartyAcceptLog(path)
    assert second.count == 1
    assert second.record((813, 624), now=when) == 2

    text = path.read_text(encoding="utf-8")
    assert "[2026-12-16 21:00:00]" in text
    assert "[AUTO_PARTY_ACCEPT] count=1 click=812,623" in text
    assert "[AUTO_PARTY_ACCEPT] count=2 click=813,624" in text
    assert PartyAcceptLog(path).count == 2
