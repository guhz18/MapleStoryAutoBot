"""Storage-cap management for local screenshot evidence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass(frozen=True)
class CapturePruneResult:
    deleted: int
    freed_bytes: int
    kept: int
    total_bytes: int
    skipped_errors: int = 0


def prune_captures(directory: str | Path, max_bytes: int) -> CapturePruneResult:
    """Delete the oldest image captures until their total size is within the cap.

    Images are taken recursively (the lie detector can create frame directories).
    Non-image files are left alone.  At least the newest image is retained even
    if it alone exceeds the cap, so the latest evidence is never removed during
    a save.  Files are selected by modification time, oldest first.
    """
    root = Path(directory)
    if max_bytes < 0 or not root.is_dir():
        return CapturePruneResult(0, 0, 0, 0)
    entries: list[tuple[int, Path, int]] = []
    try:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append((stat.st_mtime_ns, path, int(stat.st_size)))
    except OSError:
        pass
    if not entries:
        return CapturePruneResult(0, 0, 0, 0)
    entries.sort(key=lambda item: (item[0], str(item[1]).casefold()))
    total = sum(item[2] for item in entries)
    deleted = 0
    freed = 0
    skipped_errors = 0
    for _mtime, path, size in entries[:-1]:
        if total <= max_bytes:
            break
        try:
            path.unlink()
        except OSError:
            skipped_errors += 1
            continue
        deleted += 1
        freed += size
        total -= size
    return CapturePruneResult(
        deleted=deleted,
        freed_bytes=freed,
        kept=len(entries) - deleted,
        total_bytes=total,
        skipped_errors=skipped_errors,
    )
