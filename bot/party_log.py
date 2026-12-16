"""Append-only text log and cumulative count for auto-accepted party invites."""
from __future__ import annotations

import re
import threading
from datetime import datetime
from pathlib import Path

EVENT_TAG = "[AUTO_PARTY_ACCEPT]"
_COUNT_RE = re.compile(r"\bcount=(\d+)\b")


class PartyAcceptLog:
    """Persist each accepted invitation with a cumulative count and timestamp."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.count = self._read_count()

    def _read_count(self) -> int:
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return 0
        counts: list[int] = []
        for line in text.splitlines():
            if EVENT_TAG not in line:
                continue
            match = _COUNT_RE.search(line)
            if match:
                counts.append(int(match.group(1)))
        return max(counts, default=0)

    def record(self, click: tuple[int, int] | None = None,
               now: datetime | None = None) -> int:
        """Append one accepted confirmation; return the new cumulative count."""
        stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            count = self.count + 1
            fields = f"count={count}"
            if click is not None:
                fields += f" click={int(click[0])},{int(click[1])}"
            line = f"[{stamp}] {EVENT_TAG} {fields}\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
            self.count = count
            return count
