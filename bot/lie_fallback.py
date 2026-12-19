"""Dependency-free fallback for the lie-detector tracking mini-game.

The optional EasyMaple motion model needs a white initial shape.  This
client also uses a later, fading green crosshair variant, and the model can
miss it entirely when the solver starts after the white countdown phase (the
2026-12-19 18:31 failure: 45 s with ``target=None``).  This fallback uses the
distinctive green target and keeps a short constant-velocity prediction when
the target becomes nearly transparent.

Targets are returned in the solver's scaled frame coordinates, exactly like
``MotionLieDetectorSolver.process``.  No model weights or third-party code are
required.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

# Same client box detector used by the main lie driver.  Keeping a local copy
# means the fallback also works when the optional reference checkout is absent.
BOX_LO = np.array([8, 45, 50], np.uint8)
BOX_HI = np.array([33, 210, 255], np.uint8)
BOX_W_RANGE = (0.45, 0.65)
BOX_H_RANGE = (0.55, 0.78)
BOX_ASPECT_RANGE = (1.20, 1.90)

GREEN_LO = np.array([32, 55, 45], np.uint8)
GREEN_HI = np.array([92, 255, 255], np.uint8)
GREEN_PREDICT_SECONDS = 1.25


def detect_client_box(frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the large tan lie-detector play box in a 1284x722 solver frame."""
    h, w = frame_bgr.shape[:2]
    if h < 200 or w < 300:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BOX_LO, BOX_HI)
    roi = np.zeros_like(mask)
    roi[int(h * 0.08):int(h * 0.93), int(w * 0.15):int(w * 0.85)] = 255
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if not (BOX_W_RANGE[0] * w <= bw <= BOX_W_RANGE[1] * w):
            continue
        if not (BOX_H_RANGE[0] * h <= bh <= BOX_H_RANGE[1] * h):
            continue
        if not (BOX_ASPECT_RANGE[0] <= aspect <= BOX_ASPECT_RANGE[1]):
            continue
        if fill < 0.75:
            continue
        if best is None or area > best[0]:
            best = (area, (x, y, bw, bh))
    return best[1] if best else None


def find_green_target(frame_bgr: np.ndarray,
                      box: Sequence[int] | None = None) -> tuple[float, float] | None:
    """Return the green target centre, in solver-frame pixels.

    Strict colour first, then a loose pass for the faded target.  The loose
    pass additionally requires a positive green excess so tan camouflage and
    the bright HP/MP HUD cannot win.
    """
    if box is None:
        box = detect_client_box(frame_bgr)
    if box is None:
        return None
    x, y, w, h = (int(v) for v in box)
    if w <= 0 or h <= 0:
        return None
    roi = frame_bgr[y:y + h, x:x + w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    strict = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    # Loose pass: retain low-alpha green pixels but require actual green excess.
    loose = cv2.inRange(hsv, np.array([25, 25, 25], np.uint8),
                        np.array([100, 255, 255], np.uint8))
    b, g, r = cv2.split(roi)
    excess = ((g.astype(np.int16) > r.astype(np.int16) + 3) &
              (g.astype(np.int16) > b.astype(np.int16) + 8))
    loose &= (excess.astype(np.uint8) * 255)
    dilate = np.ones((3, 3), np.uint8)
    for mask in (strict, loose):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, dilate)
        n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        for i in range(1, n):
            bx, by, bw, bh, area = (int(v) for v in stats[i])
            if area < 5:
                continue
            # The target is a compact icon (roughly 10-80 px across).  Do not
            # lock on a broad green lighting tint covering the whole box.
            if bw > max(120, int(w * 0.35)) or bh > max(120, int(h * 0.45)):
                continue
            if bw < 2 or bh < 2:
                continue
            # Prefer area and compactness; round HUD elements never enter the
            # play box, but map/character scenery can.
            score = area * min(1.0, 1.8 / max(1.0, bw / max(1.0, bh)))
            if best is None or score > best[0]:
                best = (score, cents[i][0], cents[i][1])
        if best is not None:
            return float(x + best[1]), float(y + best[2])
    return None


@dataclass
class _Track:
    x: float
    y: float
    t: float
    vx: float = 0.0
    vy: float = 0.0


class GreenShapeSolver:
    """Small API-compatible target solver used when the motion model misses.

    It exposes the handful of attributes the lie driver reads: ``state``,
    ``box``, ``box_center`` and ``process``.  Acquisition uses the green
    target directly, including a constant-velocity prediction during the
    near-transparent part of the round.
    """

    def __init__(self) -> None:
        self.box: tuple[int, int, int, int] | None = None
        self.box_center: tuple[float, float] | None = None
        self.state = "WAIT"
        self.target: tuple[float, float] | None = None
        self.detected: bool = False
        self._last: _Track | None = None
        self._last_seen: float | None = None
        self._acquired: bool = False

    def reset(self) -> None:
        self.box = None
        self.box_center = None
        self.state = "WAIT"
        self.target = None
        self.detected = False
        self._last = None
        self._last_seen = None
        self._acquired = False

    def process(self, frame_bgr: np.ndarray, cursor_xy=None, t=None):
        now = float(t) if t is not None else time.perf_counter()
        box = detect_client_box(frame_bgr)
        if box is None:
            self.box = None
            self.box_center = None
            self.target = None
            self.detected = False
            self.state = "WAIT"
            return None
        self.box = box
        x, y, w, h = box
        self.box_center = (x + w / 2.0, y + h / 2.0)
        found = find_green_target(frame_bgr, box)
        self.detected = found is not None
        if found is not None:
            fx, fy = found
            dx, dy, dt = 0.0, 0.0, 0.0
            if self._last is not None:
                dt = max(1e-3, now - self._last.t)
                if dt <= 0.75:
                    dx = (fx - self._last.x) / dt
                    dy = (fy - self._last.y) / dt
                    # Damp wild jumps caused by a background green pixel.
                    self._last.vx = 0.65 * self._last.vx + 0.35 * dx
                    self._last.vy = 0.65 * self._last.vy + 0.35 * dy
                self._last.x, self._last.y, self._last.t = fx, fy, now
            else:
                self._last = _Track(fx, fy, now)
            self.target = (fx, fy)
            self._last_seen = now
            self._acquired = True
            self.state = "TRACK"
            return self.target
        # Target faded or briefly occluded: extrapolate the last motion for a
        # short grace window.  The driver keeps moving the cursor with it.
        if self._acquired and self._last is not None and self._last_seen is not None:
            age = now - self._last_seen
            if age <= GREEN_PREDICT_SECONDS:
                px = self._last.x + self._last.vx * age
                py = self._last.y + self._last.vy * age
                px = min(max(px, x + 4.0), x + w - 4.0)
                py = min(max(py, y + 4.0), y + h - 4.0)
                self.target = (px, py)
                self.state = "TRACK"
                return self.target
        self.target = None
        self.state = "ACQUIRE"
        return None


class SimpleCursorPilot:
    """Minimal stand-in for EasyMaple's CursorPilot used by the lie driver."""

    def __init__(self, start) -> None:
        self.pos = [float(start[0]), float(start[1])]

    def step(self, target) -> None:
        if target is None:
            return
        tx, ty = float(target[0]), float(target[1])
        dx, dy = tx - self.pos[0], ty - self.pos[1]
        dist = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        # A human-like bounded speed; the driver calls this up to 30 Hz.
        step = min(dist, 26.0)
        self.pos[0] += dx / dist * step
        self.pos[1] += dy / dist * step
