"""Read the game's pickup message log for RL reward feedback.

This module only *measures* whether the environment acknowledged a pickup.
It never decides, triggers or overrides a pickup action.  The RL policy owns
the pickup action (single or burst); the Windows OCR bridge is a reward
channel, just like the HP/EXP gauges are reward channels.
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Any, Callable, Iterable

import numpy as np

# The System-message log in the fixed 2049x1152 client sits above the
# quick-slot dock on the right.  Keep the crop clear of the quick-slot keys
# so their labels are not mistaken for game messages.
DEFAULT_LOG_REGION = (1600, 700, 2049, 930)

# Windows OCR can split bytes and Chinese words with spaces, and occasionally
# drops a trailing character.  Match the stable part of the message prefix.
PICKUP_PREFIXES = (
    "获取物品", "获得物品", "獲得物品", "得到物品",
    "获取金币", "获得金币", "獲得金幣", "得到金币",
)
PICKUP_SHORT_PREFIXES = (
    "获取物", "获得物", "獲得物", "得到物",
    "获取金", "获得金", "獲得金", "得到金",
)


def normalize_message(text: Any) -> str:
    """Remove OCR spacing and common punctuation variations."""
    value = str(text or "")
    return re.sub(r"[\s·•・]+", "", value)


def is_pickup_message(text: Any) -> bool:
    """True for item/coin pickup acknowledgements, not EXP messages."""
    normalized = normalize_message(text)
    if any(prefix in normalized for prefix in PICKUP_PREFIXES):
        return True
    return any(prefix in normalized for prefix in PICKUP_SHORT_PREFIXES)


class PickupFeedback:
    """Count new pickup messages in the game's fixed system-log region.

    ``recognizer`` may be injected for tests: it receives the native-size
    PIL crop and returns an iterable of OCR text lines.  The production
    default lazily creates the built-in Chinese Windows OCR engine.
    """

    def __init__(self, *, region: tuple[int, int, int, int] = DEFAULT_LOG_REGION,
                 recognizer: Callable[[Any], Iterable[str]] | None = None,
                 log: Callable[[str], None] | None = None):
        self.region = tuple(int(v) for v in region)
        if len(self.region) != 4:
            raise ValueError("region must be (left, top, right, bottom)")
        self._recognizer = recognizer
        self._log = log
        self._engine = None
        self._disabled_reason = ""
        self._previous: list[str] = []
        self._initialized = False
        self.total = 0
        self.last_error = ""

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    def reset(self) -> None:
        """Forget the baseline, e.g. when starting a fresh RL session."""
        self._previous = []
        self._initialized = False

    def _warn_ocr_unavailable(self, reason: str) -> None:
        if self._disabled_reason:
            return
        self._disabled_reason = reason
        if self._log is not None:
            self._log(f"pickup feedback OCR unavailable: {reason}")

    def _make_engine(self):
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        engine = None
        try:
            tags = [
                lang.language_tag
                for lang in OcrEngine.available_recognizer_languages
            ]
        except Exception:
            tags = []
        for tag in ("zh-Hans-CN", "zh-CN", "zh-Hans"):
            if tag in tags:
                engine = OcrEngine.try_create_from_language(Language(tag))
                if engine is not None:
                    break
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("no OCR language installed")
        tag = getattr(
            getattr(engine, "recognizer_language", None), "language_tag", ""
        )
        if tag and not tag.lower().startswith("zh"):
            raise RuntimeError(f"Chinese OCR language unavailable (got {tag})")
        return engine

    def _recognize_default(self, crop) -> list[str]:
        from PIL import Image
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap,
        )
        from winrt.windows.storage.streams import DataWriter

        if self._engine is None:
            self._engine = self._make_engine()
        rgb = crop.convert("RGB")
        red, green, blue = rgb.split()
        alpha = Image.new("L", rgb.size, 255)
        writer = DataWriter()
        writer.write_bytes(
            Image.merge("RGBA", (blue, green, red, alpha)).tobytes()
        )
        buffer = writer.detach_buffer()
        bitmap = SoftwareBitmap(
            BitmapPixelFormat.BGRA8,
            rgb.width,
            rgb.height,
            BitmapAlphaMode.IGNORE,
        )
        bitmap.copy_from_buffer(buffer)
        try:
            async def _run():
                return await self._engine.recognize_async(bitmap)

            result = asyncio.run(_run())
            return [
                str(getattr(line, "text", ""))
                for line in (getattr(result, "lines", None) or [])
            ]
        finally:
            try:
                bitmap.close()
            except Exception:
                pass

    def _crop(self, frame):
        from PIL import Image

        if isinstance(frame, Image.Image):
            image = frame
        else:
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise ValueError("frame must be an RGB image or array")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            image = Image.fromarray(arr[:, :, :3])
        left, top, right, bottom = self.region
        width, height = image.size
        left = max(0, min(int(left), width))
        top = max(0, min(int(top), height))
        right = max(left + 1, min(int(right), width))
        bottom = max(top + 1, min(int(bottom), height))
        return image.crop((left, top, right, bottom))

    def _recognize(self, crop) -> list[str]:
        if self._recognizer is not None:
            return list(self._recognizer(crop))
        return self._recognize_default(crop)

    def observe(self, frame) -> int:
        """Return the number of new pickup messages in ``frame``.

        The first call establishes a baseline and returns zero.  Example:
        a burst picking up two differently named items returns 2 on the
        first frame that shows both messages.  The OCR result is deliberately
        compared as a multiset so repeated identical item names still count
        when additional copies become visible.
        """
        if self._disabled_reason:
            return 0
        try:
            crop = self._crop(frame)
            lines = self._recognize(crop)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._warn_ocr_unavailable(self.last_error)
            return 0
        current = [
            normalize_message(line) for line in lines
            if is_pickup_message(line)
        ]
        if not self._initialized:
            self._previous = current
            self._initialized = True
            return 0
        previous_count = Counter(self._previous)
        current_count = Counter(current)
        new_count = sum(
            max(0, count - previous_count.get(text, 0))
            for text, count in current_count.items()
        )
        self._previous = current
        self.total += new_count
        return int(new_count)
