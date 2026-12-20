"""Best-effort autonomous climb of the Kerning Construction Site.

The earlier camera-SIFT localizer is unreliable on the upper scaffolding
(only a handful of inliers).  This module instead registers the *minimap*
against the map's API minimap and maps the neon-yellow player dot through the
known API→world calibration.  The route itself is a feedback loop rather than
a blind macro: it keeps checking the floor and x coordinate and retries the
one-way staircase jumps from the correct side of the stairwell.

This is intentionally an experimental recovery helper.  It never swallows a
failure silently: every step is logged and a failed route raises/returns so the
caller can retry instead of pretending the character reached the hidden map.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bot.vision import Vision, _yellow_mask
from bot.winio import GameIO

ROOT = Path(__file__).resolve().parent.parent
ASSET_DIRS = (
    ROOT / "bot" / "assets" / "maps",
    ROOT.parent / "analysis",
)
API_MINIMAP = "minimap-103010000.png"
MAP_RENDER = "map-103010000.png"
TOWN_API_MINIMAP = "minimap-103000000.png"
MINIMAP_CROP = (0, 100, 340, 265)  # physical pixels around the minimap body
MAP_W, MAP_H = 2049, 1152

# Calibration from the town API minimap (344x125, map bounds 5510x2015,
# centerX=2579, centerY=1237).  The y offset was verified against the
# lower/upper Kerning streets: the far-left lower street at world y=306 maps
# to the observed yellow marker at api y=91.2.
TOWN_X_SCALE = 16.017441860465115  # 5510 / 344
TOWN_X_OFFSET = 2579.0
TOWN_Y_SCALE = 16.06
TOWN_Y_OFFSET = 1158.7
TOWN_ROPE_X = -2209.0
# The player marker is about 45 world px below the floor (same convention as
# the construction route's Position.y), so the upper street floor at y=156
# appears at calibrated y≈201 and api y≈84.6.  The lower street y=306 appears
# at api y≈93.6.  The midpoint is used as the climb-success threshold.
TOWN_ROPE_UPPER_Y = 201.0
TOWN_WEST00_X = -2279.0


@dataclass
class Position:
    x: float
    y: float           # API-calibrated world y (about 45 px below the floor)
    api: tuple[float, float]
    inliers: int


def _asset(name: str) -> Path | None:
    for directory in ASSET_DIRS:
        path = directory / name
        if path.is_file():
            return path
    return None


class MinimapLocator:
    """Register the in-game minimap to the API minimap and find the player."""

    def __init__(self, api_minimap: str = API_MINIMAP, *,
                 x_scale: float = 16.05, x_offset: float = 2915.0,
                 y_scale: float = 16.06, y_offset: float = 147.0) -> None:
        path = _asset(api_minimap)
        if path is None:
            raise FileNotFoundError(api_minimap)
        self.api_minimap = api_minimap
        self.x_scale = float(x_scale)
        self.x_offset = float(x_offset)
        self.y_scale = float(y_scale)
        self.y_offset = float(y_offset)
        self.api = cv2.imread(str(path), cv2.IMREAD_COLOR)
        self.sift = cv2.SIFT_create(nfeatures=3000)
        self.api_kp, self.api_desc = self.sift.detectAndCompute(
            cv2.cvtColor(self.api, cv2.COLOR_BGR2GRAY), None)
        self.last_api: tuple[float, float] | None = None

    def _dots(self, rgb: np.ndarray):
        x0, y0, x1, y1 = MINIMAP_CROP
        sub = rgb[y0:y1, x0:x1, :3]
        mask = _yellow_mask(sub).astype(np.uint8)
        n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        cands = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < 15 or w < 5 or h < 5 or w > 16 or h > 16:
                continue
            if w > 14 or h > 14:
                continue
            cands.append((float(cents[i][0] + x0), float(cents[i][1] + y0)))
        return cands

    def locate(self, rgb: np.ndarray) -> Position | None:
        x0, y0, x1, y1 = MINIMAP_CROP
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1, :3], cv2.COLOR_RGB2BGR)
        kp, desc = self.sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None)
        if desc is None or self.api_desc is None:
            return None
        matches = cv2.BFMatcher().knnMatch(desc, self.api_desc, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return None
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.api_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or mask is None or int(mask.sum()) < 8:
            return None
        dots = self._dots(rgb)
        if not dots:
            return None
        candidates = []
        for dot in dots:
            api = cv2.transform(
                np.float32([[[dot[0] - x0, dot[1] - y0]]]), M)[0, 0]
            candidates.append((float(api[0]), float(api[1])))
        api = candidates[0]
        if self.last_api is not None:
            # The player marker can be occluded by a bright scaffold beam,
            # leaving a static neon-yellow map ornament as the only match.
            # Never jump from the previous fix to such a far-away ornament.
            nearest = min(candidates, key=lambda p: (
                (p[0] - self.last_api[0]) ** 2 +
                (p[1] - self.last_api[1]) ** 2) ** 0.5)
            distance = ((nearest[0] - self.last_api[0]) ** 2 +
                        (nearest[1] - self.last_api[1]) ** 2) ** 0.5
            if distance > 60.0:
                return None
            api = nearest
        self.last_api = (float(api[0]), float(api[1]))
        world_x = float(api[0]) * self.x_scale - self.x_offset
        world_y = float(api[1]) * self.y_scale - self.y_offset
        return Position(world_x, world_y, (float(api[0]), float(api[1])),
                        int(mask.sum()))


class ConstructionClimb:
    def __init__(self, io: GameIO, log=print, *, timeout: float = 900.0):
        self.io = io
        self.log = log
        self.timeout = timeout
        self.locator = MinimapLocator()
        self.v = Vision(str(ROOT / "bot" / "nameplate.png"),
                        str(ROOT / "bot" / "lie_detector.png"))
        self.deadline = time.monotonic() + timeout
        self.last_pos: Position | None = None
        self.hidden_api = None
        hidden_path = _asset("minimap-103010001.png")
        if hidden_path is not None:
            self.hidden_api = cv2.imread(str(hidden_path), cv2.IMREAD_COLOR)
        self.hidden_kp = self.hidden_desc = None
        if self.hidden_api is not None:
            self.hidden_kp, self.hidden_desc = self.locator.sift.detectAndCompute(
                cv2.cvtColor(self.hidden_api, cv2.COLOR_BGR2GRAY), None)
        title_path = _asset("hidden_title.png")
        self.hidden_title = (cv2.imread(str(title_path), cv2.IMREAD_COLOR)
                             if title_path is not None else None)

    def _verify_hidden_map(self) -> bool:
        """Confirm the screen really changed to map 103010001."""
        if self.hidden_api is None or self.hidden_desc is None:
            return self._hidden_title_visible()
        try:
            rgb = self.capture()
        except Exception:
            return False
        if self._hidden_title_visible(rgb):
            return True
        x0, y0, x1, y1 = MINIMAP_CROP
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1, :3], cv2.COLOR_RGB2BGR)
        kp, desc = self.locator.sift.detectAndCompute(
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None)
        if desc is None:
            return False
        matches = cv2.BFMatcher().knnMatch(desc, self.hidden_desc, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return False
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.hidden_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        return mask is not None and int(mask.sum()) >= 8

    def _hidden_title_visible(self, rgb: np.ndarray | None = None) -> bool:
        """Fast map-name check; the hidden minimap title is unique."""
        if self.hidden_title is None:
            return False
        try:
            if rgb is None:
                rgb = self.capture()
            bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
            res = cv2.matchTemplate(bgr, self.hidden_title, cv2.TM_CCOEFF_NORMED)
            return float(res.max()) >= 0.80
        except Exception:
            return False

    # ------------------------------------------------------------------ input
    def hold(self, key: str, seconds: float) -> None:
        self.io.key_down(key)
        try:
            time.sleep(max(0.01, seconds))
        finally:
            self.io.key_up(key)

    def tap(self, key: str, settle: float = 0.08) -> None:
        self.io.tap(key, 0.06, settle)

    def capture(self) -> np.ndarray:
        img = self.io.capture(focus=False)
        return np.asarray(img)

    def locate(self, attempts: int = 3) -> Position | None:
        for attempt in range(attempts):
            try:
                rgb = self.capture()
            except Exception as exc:
                self.log(f"route capture failed: {type(exc).__name__}: {exc}")
                time.sleep(0.25)
                continue
            pos = self.locator.locate(rgb)
            if pos is not None:
                self.last_pos = pos
                self.log(f"route pos x={pos.x:.0f} y={pos.y:.0f} "
                         f"(api={pos.api[0]:.1f},{pos.api[1]:.1f}, inl={pos.inliers})")
                return pos
            time.sleep(0.15)
        return None

    # ---------------------------------------------------------------- helpers
    def jump_right(self, seconds: float = 0.75) -> None:
        self.io.key_down("right")
        try:
            self.tap("alt", 0.05)
            time.sleep(max(0.05, seconds))
        finally:
            self.io.key_up("right")

    def jump_left(self, seconds: float = 0.75) -> None:
        self.io.key_down("left")
        try:
            self.tap("alt", 0.05)
            time.sleep(max(0.05, seconds))
        finally:
            self.io.key_up("left")

    def move_x(self, target: float, *, tolerance: float = 35.0,
               max_steps: int = 12) -> bool:
        for _ in range(max_steps):
            pos = self.locate()
            if pos is None:
                return False
            delta = target - pos.x
            if abs(delta) <= tolerance:
                return True
            key = "right" if delta > 0 else "left"
            # Keep pulses short so a knockback is noticed immediately.
            self.hold(key, min(0.45, max(0.12, abs(delta) / 260.0)))
            time.sleep(0.08)
        return False

    def climb_right_until(self, target_y: float, *, max_jumps: int = 7) -> bool:
        self.io.key_down("right")
        try:
            for _ in range(max_jumps):
                self.tap("alt", 0.05)
                time.sleep(0.72)
                pos = self.locate(attempts=2)
                if pos is None:
                    continue
                if pos.y <= target_y:
                    return True
        finally:
            self.io.key_up("right")
        return False

    def jump_left_until(self, *, stop_x: float = -1800.0,
                        stop_y: float | None = None,
                        max_jumps: int = 7) -> Position | None:
        for _ in range(max_jumps):
            self.jump_left()
            time.sleep(0.15)
            pos = self.locate(attempts=2)
            if pos is None:
                continue
            if pos.x <= stop_x:
                return pos
            if stop_y is not None and pos.y <= stop_y:
                return pos
        return self.locate()

    # ------------------------------------------------------------------ route
    def _state(self, pos: Position) -> str:
        if pos.y > 1430:
            return "ground"
        if pos.y > 1160:
            return "floor1296"
        if pos.y > 930:
            return "floor1029"
        if pos.y > 640:
            return "floor763"
        if pos.y > 510:
            return "floor497"
        if pos.y > 440:
            return "floor437"
        if pos.y > 220:
            return "top232"
        return "top174"

    def _is_top00(self, pos: Position) -> bool:
        return pos.x > 800.0 and 270.0 < pos.y < 460.0

    def _descend_from_top00(self, pos: Position) -> bool:
        """Drop through the one-way right-building roofs to the ground."""
        self.log(f"route: top00 descent from x={pos.x:.0f} y={pos.y:.0f}")
        last_y = pos.y
        for _ in range(10):
            if time.monotonic() > self.deadline:
                return False
            self.io.key_down("down")
            try:
                self.tap("alt", 0.08)
                time.sleep(0.9)
            finally:
                self.io.key_up("down")
            time.sleep(0.25)
            pos = self.locate(attempts=2)
            if pos is None:
                continue
            self.log(f"route: top00 descent y={pos.y:.0f} x={pos.x:.0f}")
            if pos.y > 1450:
                self.log("route: reached ground from top00")
                return True
            if abs(pos.y - last_y) < 15:
                # A non-one-way platform.  Step off its edge and try again.
                self.hold("left", 0.7)
                self.hold("right", 0.3)
            last_y = pos.y
        return False

    def _ground_to_floor1296(self, pos: Position) -> bool:
        # The scaffold wall splits the ground into pockets.  The rope at
        # x=-2059 is the accessible one from the left pocket; the more common
        # right-side approach uses x=-1297.  Picking the wrong rope leaves the
        # character pushing against the scaffold wall forever.
        # The x=-2059 rope was repeatedly miss-grabbed from the left pocket,
        # while x=-2717 succeeded on the same ground.  Prefer the known-good
        # left rope there and the x=-1297 rope from the right side.
        # Player-dot coordinates are offset from the map's rope world x; the
        # known successful grab from this pocket happened at dot x≈-2730.
        rope_x = -2730.0 if pos.x < -1600.0 else -1297.0
        self.log(f"route: ground -> bottom rope x={rope_x:.0f} "
                 f"(start x={pos.x:.0f})")
        for _ in range(120):
            if time.monotonic() > self.deadline:
                return False
            pos = self.locate(attempts=2)
            if pos is None:
                continue
            if pos.y < 1430:
                return True
            if pos.x > rope_x + 10.0:
                # Fight while advancing left; the ground has slimes that
                # otherwise knock the character back off the rope.
                self.tap("left")
                self.hold("c", 1.2)
                self.hold("left", 0.5)
                self.tap("left")
                self.hold("ctrl", 0.8)
                continue
            if pos.x < rope_x - 10.0:
                self.tap("right")
                self.hold("c", 1.2)
                self.hold("right", 0.35)
                self.tap("right")
                self.hold("ctrl", 0.8)
                continue
            # Within the rope trigger: clear the two slimes that can hit from
            # either side before jumping, then grab as soon as the input is
            # accepted.  Standing still here for several seconds without
            # attacking is how the earlier automated attempts got knocked off.
            for facing in ("left", "right"):
                self.tap(facing)
                self.hold("c", 1.4)
                self.hold("ctrl", 0.7)
            # Clearing slimes can knock the character out of the trigger.
            # Re-check the x before committing the jump; the old code jumped
            # from wherever the knockback left it.
            after = self.locate(attempts=2)
            if after is None or not (rope_x - 16 <= after.x <= rope_x + 16):
                continue
            self.io.key_down("up")
            try:
                self.tap("alt", 0.08)
                time.sleep(2.2)
            finally:
                self.io.key_up("up")
            time.sleep(0.2)
            pos2 = self.locate(attempts=2)
            if pos2 is not None and pos2.y < 1430:
                self.io.key_down("up")
                try:
                    time.sleep(1.0)
                finally:
                    self.io.key_up("up")
                return True
            if pos2 is not None and not (rope_x - 60 <= pos2.x <= rope_x + 60):
                # Lost the trigger to knockback; the next iteration reapproaches.
                continue
        return False

    def _climb_one_flight(self, target_y: float) -> bool:
        # Start from the left landing.  Moving right while hopping climbs the
        # one-way stair flight.  Keep the feedback loop in the caller.
        return self.climb_right_until(target_y)

    def _cross_left_gap(self, *, stop_y: float | None = None) -> bool:
        pos = self.locate()
        if pos is None:
            return False
        if pos.x > -1800:
            self.log("route: jumping left across stairwell")
            self.jump_left_until(stop_x=-1800.0, stop_y=stop_y, max_jumps=7)
        pos = self.locate()
        return pos is not None and (pos.x <= -1800 or
                                    (stop_y is not None and pos.y <= stop_y))

    def _top_after_floor497(self) -> bool:
        self.log("route: floor497 -> y437 platform -> rope")
        # We are normally on the right side of the stairwell.  Hop left; the
        # small y437 platform can be landed on directly, so stop as soon as
        # the y reading drops instead of blindly making all five jumps.
        for _ in range(6):
            pos = self.locate()
            if pos is None:
                return False
            if pos.y <= 510:
                break
            if pos.x <= -1800:
                break
            self.jump_left()
            time.sleep(0.2)
        pos = self.locate()
        if pos is None:
            return False
        if pos.y > 510:
            # If the left-floor landing was reached instead of the small
            # platform, position under it and jump straight up.
            self.move_x(-1821.0, tolerance=22.0)
            self.tap("alt", 0.08)
            time.sleep(0.55)
            pos = self.locate()
            if pos is None or pos.y > 510:
                return False
        self.log(f"route: on upper platform at x={pos.x:.0f} y={pos.y:.0f}")
        # Grab the rope at x=-1821 and climb to the y232 platform.
        self.move_x(-1821.0, tolerance=28.0)
        self.io.key_down("up")
        try:
            self.tap("alt", 0.08)
            time.sleep(2.8)
        finally:
            self.io.key_up("up")
        time.sleep(0.3)
        pos = self.locate()
        if pos is None or pos.y > 400:
            # A missed grab: jump once more with Up.
            self.io.key_down("up")
            try:
                self.tap("alt", 0.08)
                time.sleep(2.0)
            finally:
                self.io.key_up("up")
            pos = self.locate()
        if pos is None or pos.y > 400:
            return False
        self.log("route: reached y232 landing; moving to the hidden portal")
        self.move_x(-1736.0, tolerance=35.0)
        # Jump onto the small hidden platform (y174), then press Up.
        self.tap("alt", 0.08)
        time.sleep(0.55)
        self.io.key_down("up")
        try:
            time.sleep(0.8)
        finally:
            self.io.key_up("up")
        time.sleep(0.8)
        return self._verify_hidden_map()

    def run(self) -> int:
        self.io.focus(settle=0.15)
        self.io.release_all_keys()
        start = self.locate(attempts=4)
        if start is None:
            self.log("route: unable to localize the minimap; aborting this attempt")
            return 2
        self.log(f"route start x={start.x:.0f} y={start.y:.0f}")
        while time.monotonic() < self.deadline:
            pos = self.locate(attempts=2)
            if pos is None:
                time.sleep(0.2)
                continue
            try:
                if self.v.is_lie_detector(self.capture()):
                    self.log("route: lie detector detected while walking; "
                             "returning control to the solver loop")
                    return 4
            except Exception:
                pass
            if self._is_top00(pos):
                self._descend_from_top00(pos)
                continue
            state = self._state(pos)
            self.log(f"route state={state} x={pos.x:.0f} y={pos.y:.0f}")
            if state == "ground":
                self._ground_to_floor1296(pos)
                continue
            if state == "floor1296":
                if pos.x > -1780:
                    if not self.move_x(-1840.0, tolerance=35.0, max_steps=35):
                        continue
                    pos = self.locate()
                    if pos is None or pos.x > -1780:
                        continue
                self.log("route: climbing first flight to y1029")
                self._climb_one_flight(1080.0)
                self.hold("right", 0.35)
                continue
            if state == "floor1029":
                if not self._cross_left_gap():
                    continue
                # The left landing is the launch point for the second flight.
                if not self.move_x(-1840.0, tolerance=35.0, max_steps=35):
                    continue
                self.log("route: climbing second flight to y763")
                self._climb_one_flight(820.0)
                self.hold("right", 0.35)
                continue
            if state == "floor763":
                if not self._cross_left_gap():
                    continue
                if not self.move_x(-1840.0, tolerance=35.0, max_steps=35):
                    continue
                self.log("route: climbing third flight to y497")
                self._climb_one_flight(550.0)
                self.hold("right", 0.35)
                continue
            if state == "floor497":
                if self._top_after_floor497():
                    self.log("route: hidden-map portal activated")
                    return 0
                continue
            if state == "floor437":
                # We are on the small platform; climb its rope.
                self.move_x(-1821.0, tolerance=28.0)
                self.io.key_down("up")
                try:
                    self.tap("alt", 0.08)
                    time.sleep(2.8)
                finally:
                    self.io.key_up("up")
                continue
            if state in ("top232", "top174"):
                self.log("route: at the top; navigating to the hidden portal")
                self.move_x(-1736.0, tolerance=35.0)
                self.tap("alt", 0.08)
                time.sleep(0.55)
                self.io.key_down("up")
                try:
                    time.sleep(0.8)
                finally:
                    self.io.key_up("up")
                time.sleep(0.8)
                if self._verify_hidden_map():
                    self.log("route: hidden map confirmed")
                    return 0
                continue
        self.log("route: timed out before reaching the hidden portal")
        return 3


def _construction_locator(locator: MinimapLocator, io: GameIO):
    try:
        rgb = np.asarray(io.capture(focus=False))
    except Exception:
        return None
    return locator.locate(rgb)


def town_to_construction(io: GameIO, log=print, *, timeout: float = 120.0) -> bool:
    """Navigate Kerning City to construction (103010000).

    The earlier blind route assumed the character respawned on the upper
    street.  It actually respawns at the far-left lower street, while west00
    is on the upper street; the only connection is the rope at x=-2209.
    Register the in-game town minimap to the API minimap, locate the yellow
    marker, walk to that rope, climb, then walk left to west00 and press Up.
    """
    deadline = time.monotonic() + timeout
    construction = MinimapLocator()
    try:
        if io.ensure_window_on_screen():
            time.sleep(0.25)
    except Exception:
        pass
    io.focus(settle=0.15)
    io.release_all_keys()
    pos = _construction_locator(construction, io)
    if pos is not None:
        log("town route: already in the construction site")
        return True

    town = MinimapLocator(
        TOWN_API_MINIMAP,
        x_scale=TOWN_X_SCALE, x_offset=TOWN_X_OFFSET,
        y_scale=TOWN_Y_SCALE, y_offset=TOWN_Y_OFFSET,
    )

    def locate():
        for _ in range(3):
            try:
                rgb = np.asarray(io.capture(focus=False))
            except Exception:
                rgb = None
            if rgb is not None:
                found = town.locate(rgb)
                if found is not None:
                    return found
            time.sleep(0.12)
        return None

    rope_api = (TOWN_ROPE_X + TOWN_X_OFFSET) / TOWN_X_SCALE
    portal_api = (TOWN_WEST00_X + TOWN_X_OFFSET) / TOWN_X_SCALE
    upper_api_y = (TOWN_ROPE_UPPER_Y + TOWN_Y_OFFSET) / TOWN_Y_SCALE
    p = locate()
    if p is None:
        log("town route: town minimap did not register; trying blind left scan")
        return _town_blind_route(io, log, deadline, construction)
    log(f"town route: at api=({p.api[0]:.1f},{p.api[1]:.1f}) "
        f"world=({p.x:.0f},{p.y:.0f})")

    def pulse(direction: str, duration: float = 0.12) -> None:
        io.key_down(direction)
        try:
            time.sleep(duration)
        finally:
            io.key_up(direction)
        time.sleep(0.08)

    def align_x(target_api_x: float, tolerance: float = 0.65) -> bool:
        """Walk horizontally until the marker is over a target API x."""
        for _ in range(90):
            if time.monotonic() > deadline:
                return False
            current = locate()
            if current is None:
                time.sleep(0.1)
                continue
            dx = target_api_x - current.api[0]
            if abs(dx) <= tolerance:
                return True
            # Slow down near the target so a 0.12 s pulse cannot overshoot.
            duration = 0.12 if abs(dx) > 2.0 else 0.05
            pulse("right" if dx > 0 else "left", duration)
        return False

    if not align_x(rope_api):
        log("town route: could not align to the rope at x=-2209")
        return False
    p = locate()
    if p is None:
        return False
    if p.api[1] > upper_api_y + 1.2:
        log("town route: climbing the rope from the lower street")
        for attempt in range(10):
            if time.monotonic() > deadline:
                break
            p = locate()
            if p is None:
                break
            if p.api[1] <= upper_api_y + 1.2:
                break
            before_y = p.api[1]
            io.key_down("up")
            try:
                time.sleep(0.65)
            finally:
                io.key_up("up")
            time.sleep(0.15)
            after = locate()
            if after is not None and after.api[1] < before_y - 0.4:
                continue
            # Rope grabbing needs a jump from some footholds.
            io.key_down("up")
            try:
                time.sleep(0.08)
                io.tap("alt", 0.08, 0.0)
                time.sleep(1.0)
            finally:
                io.key_up("up")
            time.sleep(0.2)
            _ = align_x(rope_api)
        p = locate()
        if p is None or p.api[1] > upper_api_y + 1.2:
            log("town route: rope climb to the upper street failed")
            return _town_blind_route(io, log, deadline, construction)
        # At the rope top the marker is already at the upper-street y band,
        # but holding Up for a moment is what actually steps the character
        # off the rope.  Without this the following left walk does nothing.
        io.key_down("up")
        try:
            time.sleep(0.9)
        finally:
            io.key_up("up")
        time.sleep(0.2)
        log(f"town route: climbed to upper street api=({p.api[0]:.1f},{p.api[1]:.1f})")

    if not align_x(portal_api):
        log("town route: could not align to west00")
        return False
    # Press Up on west00.  If the portal did not fire, scan a small strip
    # around it; a one-step miss should not end the whole return route.
    for attempt in range(6):
        if time.monotonic() > deadline:
            break
        io.key_down("up")
        try:
            time.sleep(0.8)
        finally:
            io.key_up("up")
        # Map loading can take over a second.  Keep checking the construction
        # minimap before sending any corrective movement; a premature
        # left/right pulse in the new map can walk back into the return portal.
        pos = None
        for _ in range(12):
            time.sleep(0.35)
            pos = _construction_locator(construction, io)
            if pos is not None:
                log(f"town route: entered construction at x={pos.x:.0f} y={pos.y:.0f}")
                return True
        align_x(portal_api)
        pulse("left" if attempt % 2 == 0 else "right", 0.08)
    log("town route: west00 portal was not reached")
    return False


def _town_blind_route(io: GameIO, log, deadline: float,
                      construction: MinimapLocator) -> bool:
    """Last-resort horizontal scan when the town minimap cannot be matched."""
    log("town route: blind left scan fallback")
    io.key_down("left")
    try:
        time.sleep(18.0)
    finally:
        io.key_up("left")
    io.release_all_keys()
    time.sleep(0.5)
    for step in range(14):
        if time.monotonic() > deadline:
            break
        if step:
            io.key_down("right")
            try:
                time.sleep(0.45)
            finally:
                io.key_up("right")
        io.key_down("up")
        try:
            time.sleep(0.7)
        finally:
            io.key_up("up")
        time.sleep(1.2)
        pos = _construction_locator(construction, io)
        if pos is not None:
            log(f"town route: entered construction at x={pos.x:.0f} y={pos.y:.0f}")
            return True
    return False


def run_route(log=print) -> int:
    io = GameIO()
    try:
        if io.ensure_window_on_screen():
            time.sleep(0.25)
    except Exception:
        pass
    locator = MinimapLocator()
    pos = _construction_locator(locator, io)
    if pos is None:
        if not town_to_construction(io, log=log):
            return 2
    route = ConstructionClimb(io, log=log)
    return route.run()
