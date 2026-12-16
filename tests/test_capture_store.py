import os

from bot import run_bot
from bot.capture_store import prune_captures


def _write(path, size, stamp):
    path.write_bytes(b"x" * size)
    os.utime(path, ns=(int(stamp * 1_000_000_000), int(stamp * 1_000_000_000)))


def test_prune_captures_deletes_oldest_images_first(tmp_path):
    captures = tmp_path / "captures"
    captures.mkdir()
    _write(captures / "old.png", 100, 1)
    _write(captures / "middle.jpg", 100, 2)
    _write(captures / "new.png", 100, 3)
    (captures / "keep.txt").write_text("not an image", encoding="utf-8")
    nested = captures / "evidence"
    nested.mkdir()
    _write(nested / "oldest.png", 100, 0)

    result = prune_captures(captures, max_bytes=220)

    assert result.deleted == 2
    assert not (nested / "oldest.png").exists()
    assert not (captures / "old.png").exists()
    assert (captures / "middle.jpg").exists()
    assert (captures / "new.png").exists()
    assert (captures / "keep.txt").exists()
    assert result.kept == 2
    assert result.total_bytes == 200
    assert result.freed_bytes == 200


def test_prune_captures_keeps_the_newest_image_even_over_cap(tmp_path):
    captures = tmp_path / "captures"
    captures.mkdir()
    _write(captures / "old.png", 100, 1)
    _write(captures / "new.png", 100, 2)

    result = prune_captures(captures, max_bytes=50)

    assert result.deleted == 1
    assert not (captures / "old.png").exists()
    assert (captures / "new.png").exists()
    assert result.total_bytes == 100


def test_prune_captures_without_directory_is_a_noop(tmp_path):
    result = prune_captures(tmp_path / "missing", max_bytes=1024)
    assert result.deleted == 0
    assert result.kept == 0


def test_save_capture_enforces_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(run_bot, "CAPTURE_DIR", tmp_path)
    _write(tmp_path / "old.png", 100, 1)
    _write(tmp_path / "middle.png", 100, 2)

    class FakeImage:
        def save(self, path):
            path.write_bytes(b"y" * 100)

    logs = []
    bot = object.__new__(run_bot.LiveBot)
    bot.capture_limit_mb = 0
    bot.log = logs.append

    path = bot.save_capture(FakeImage(), "new.png")

    assert path.endswith("new.png")
    assert (tmp_path / "new.png").exists()
    assert not (tmp_path / "old.png").exists()
    assert not (tmp_path / "middle.png").exists()
    assert any("capture storage limit 0 MB" in line for line in logs)
