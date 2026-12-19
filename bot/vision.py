"""Screen perception for the current 2049x1152 client capture.

All coordinates in this module are pixels in the client image (the game is
running at 150% DPI on a 2520x1680 desktop, so its 1366x768 logical client is
captured as 2049x1152 physical pixels).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Constant UI geometry (physical pixels in the 2049x1152 client).
HP_BOX = (699, 1125, 947, 1141)      # interior x0,y0,x1,y1 (x1/y1 exclusive)
MP_BOX = (951, 1125, 1200, 1141)
EXP_BOX = (1215, 1125, 1464, 1141)
MINIMAP_TERRAIN = (17, 110, 161, 235)


@dataclass
class Observation:
    dot: tuple[float, float]
    hp: int
    mp: int
    exp: float
    foreground: bool = True
    player: tuple[float, float] | None = None
    monsters: list[dict] = field(default_factory=list)
    timestamp: float = 0.0


def _yellow_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r >= 235) & (g >= 225) & (b <= 120)


def find_player_dot(img: Image.Image | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(img)
    x0, y0, x1, y1 = MINIMAP_TERRAIN
    sub = arr[y0:y1, x0:x1, :3]
    mask = _yellow_mask(sub).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6 or w < 3 or h < 3 or w > 16 or h > 16:
            continue
        # The player marker is a solid diamond; decoration dots are dimmer and
        # already rejected by the bright-yellow threshold.
        cx, cy = cents[i]
        if best is None or area > best[0]:
            best = (area, x0 + float(cx), y0 + float(cy))
    if best is None:
        raise RuntimeError(
            "player minimap dot not found; expand the minimap with + "
            "until the full map (location header + map body) is visible")
    return best[1], best[2]


def _gauge_fraction(arr: np.ndarray, box: tuple[int, int, int, int], kind: str) -> float:
    x0, y0, x1, y1 = box
    sub = arr[y0:y1, x0:x1, :3].astype(np.int16)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    if kind == "hp":
        filled = (r > 100) & (r > g + 45) & (r > b + 35)
    elif kind == "mp":
        filled = (b > 90) & (b > r + 40) & (b > g + 15)
    else:
        filled = (g > 140) & (r > 120) & (b < 105) & (g > r - 40)
    # Use the central rows so the rounded bevel doesn't skew the fraction.
    rows = slice(max(1, filled.shape[0] // 4), max(2, filled.shape[0] * 3 // 4))
    col = filled[rows].mean(axis=0)
    on = np.where(col >= 0.5)[0]
    if len(on) == 0:
        return 0.0
    # Fraction is measured against the full interior width, not just the first
    # run: some UIs show a small "shine" gap, but the bar starts at the left.
    return float((on.max() + 1) / filled.shape[1])


def read_hud(arr: np.ndarray) -> tuple[int, int, float]:
    hp = int(round(_gauge_fraction(arr, HP_BOX, "hp") * 100))
    mp = int(round(_gauge_fraction(arr, MP_BOX, "mp") * 100))
    exp = _gauge_fraction(arr, EXP_BOX, "exp") * 100
    return max(0, min(100, hp)), max(0, min(100, mp)), exp


class Vision:
    def __init__(self, nameplate_template: str | np.ndarray | None = None,
                 popup_template: str | None = None):
        self.nameplate = None
        if nameplate_template is not None:
            if isinstance(nameplate_template, str):
                self.nameplate = cv2.imread(nameplate_template, cv2.IMREAD_GRAYSCALE)
            else:
                self.nameplate = nameplate_template
        self.popup_template = None
        if popup_template is None:
            candidate = Path(__file__).resolve().parent / "lie_detector.png"
            if candidate.exists():
                popup_template = str(candidate)
        if popup_template is not None:
            self.popup_template = cv2.imread(popup_template, cv2.IMREAD_COLOR)

    def is_lie_detector(self, img: Image.Image | np.ndarray) -> bool:
        """Return True if the MapleStory lie-detector dialog is on screen."""
        if self.popup_template is None:
            return False
        arr = np.asarray(img)
        if arr.ndim != 3:
            return False
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        res = cv2.matchTemplate(bgr, self.popup_template, cv2.TM_CCOEFF_NORMED)
        return float(res.max()) >= 0.75

    def observe(self, img: Image.Image | np.ndarray, with_monsters: bool = True) -> Observation:
        arr = np.asarray(img)
        dot = find_player_dot(arr)
        hp, mp, exp = read_hud(arr)
        obs = Observation(dot=dot, hp=hp, mp=mp, exp=exp, timestamp=time.time())
        if self.nameplate is not None:
            obs.player = self.find_player(arr)
        if with_monsters:
            obs.monsters = self.find_monsters(arr)
        return obs

    # ------------------------------------------------------------------ player
    def find_player(self, arr: np.ndarray) -> tuple[float, float] | None:
        if self.nameplate is None:
            return None
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        # Search only the play field, not the fixed HUD.
        top = 250
        bottom = 1010
        res = cv2.matchTemplate(gray[top:bottom], self.nameplate, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.48:
            return None
        h, w = self.nameplate.shape
        return (loc[0] + w / 2.0, top + loc[1] + h / 2.0)

    # ---------------------------------------------------------------- monsters
    @staticmethod
    def find_monsters(arr: np.ndarray) -> list[dict]:
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        purple = ((h >= 122) & (h <= 170) & (s > 90) & (v > 55)).astype(np.uint8)
        blue = ((h >= 90) & (h <= 114) & (s > 115) & (v > 115)).astype(np.uint8)
        # Never look at the fixed HUD, the minimap, the quick-slot dock, or the
        # bottom strip where the character/items are drawn over the HUD.
        for m in (purple, blue):
            m[:60, :] = 0
            m[:370, :380] = 0
            m[1005:, :] = 0
            m[750:, 1600:] = 0
            m[:130, 1640:] = 0
        out: list[dict] = []
        for kind, mask, min_area in (("octopus", purple, 900), ("mushroom", blue, 650)):
            n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
            for i in range(1, n):
                x, y, w, hh, area = [int(z) for z in stats[i]]
                if area < min_area or w < 24 or hh < 20:
                    continue
                if kind == "mushroom":
                    # Blue mushroom caps are wider than tall; this rejects the
                    # blue portal glow and tall blue map decorations.
                    if hh > 110 or w > 240 or w < hh * 0.8:
                        continue
                else:
                    if w > 420 or hh > 180:
                        continue
                cx = float(cents[i][0])
                if kind == "octopus" and w > 112:
                    # Two or more octopuses overlapped. Split the blob into
                    # roughly sprite-sized targets so the controller can walk
                    # toward the closest member first.
                    count = max(2, int(round(w / 82.0)))
                    for j in range(count):
                        out.append(dict(kind=kind, x=x + (j + 0.5) * w / count, top=y, bottom=y + hh,
                                        width=w / count, height=hh, area=area // count, merged=count > 1))
                else:
                    out.append(dict(kind=kind, x=cx, top=y, bottom=y + hh, width=w, height=hh,
                                    area=area, merged=False))
        return out
