"""Detect and dismiss the account warning shown after a Truth Booth failure.

After a failed lie-detector round the client spends roughly ten minutes in the
Truth Booth, then teleports the character to town and shows a modal warning:

    使用测谎仪后发现你使用过非法程序。再次被发现你会被封闭账号。

The modal blocks every other input until its 确认 button is clicked.  A
previous live run stopped here and waited for a human.  Detection uses the
fixed blue message panel captured from the real client, so it does not need
OCR or the optional lie-detector model.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WARNING_DIALOG_TEMPLATE = ROOT / "bot" / "warning_dialog.png"
WARNING_CONFIRM_TEMPLATE = ROOT / "bot" / "warning_confirm.png"
PLAY_W, PLAY_H = 1366, 768
WARNING_MATCH_THRESHOLD = 0.70
# Confirm button centre relative to the top-left of the blue message panel.
WARNING_BUTTON_OFFSET = (253.0, 123.0)

_template = None
_template_checked = False


def _load_template():
    global _template, _template_checked
    if _template_checked:
        return _template
    _template_checked = True
    try:
        _template = cv2.imread(str(WARNING_DIALOG_TEMPLATE), cv2.IMREAD_COLOR)
    except Exception:
        _template = None
    return _template


def warning_dialog_point(frame_rgb):
    """Return ``(x, y, score)`` for the warning 确认 button in logical pixels.

    ``frame_rgb`` follows the rest of the project's helper convention: the RGB
    frame returned by ``GameIO.capture()``.  The dialog is centered; searching
    only the middle of the screen avoids false matches in the world/HUD.
    """
    template = _load_template()
    if template is None:
        return None
    try:
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3:
            return None
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if bgr.shape[1] != PLAY_W or bgr.shape[0] != PLAY_H:
            bgr = cv2.resize(bgr, (PLAY_W, PLAY_H), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = 300, 120, 1080, 620
        search = bgr[y0:y1, x0:x1]
        res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < WARNING_MATCH_THRESHOLD:
            return None
        bx = x0 + loc[0] + WARNING_BUTTON_OFFSET[0]
        by = y0 + loc[1] + WARNING_BUTTON_OFFSET[1]
        return float(bx), float(by), float(score)
    except Exception:
        return None


def warning_dialog_visible(frame_rgb) -> bool:
    return warning_dialog_point(frame_rgb) is not None
