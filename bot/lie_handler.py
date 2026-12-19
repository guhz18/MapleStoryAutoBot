"""Lie-detector auto-response for the MapleStory client.

This is our own driver around the motion solver from the public EasyMaple
repository (wanliAlex/easymaple, branch mainline, which had no root LICENSE at
the time of writing).  The solver analyses the panning camouflage field and
tracks the fading shape; we adapt it to this client's 150%-DPI capture by
feeding it the logical frame scaled to 1284x722 (so its 752x501 play-box at
1366x768 falls inside the solver's trained 690-770 x 410-480 size band) and
map its targets back to physical pixels.

The usual runtime flow is:
  * LiveBot detects the preparation dialog (3 s warning).
  * LiveBot calls LieDetectorRunner.solve() instead of exiting.
  * The runner follows the shape with a human-like cursor pilot, reports the
    outcome, and LiveBot resumes farming on success.
  * On failure it records evidence and stops automation instead of silently
    continuing to bot in an unknown/jailed state.  The 2026-12-15 live
    activation showed this client's play-box is 752x501 at (307,116) and is
    dimmed during the countdown, so the driver installs a client-specific
    detector/scale instead of relying on the upstream default box detector.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from .lie_fallback import (
        GreenShapeSolver,
        SimpleCursorPilot,
        detect_client_box as _fallback_detect_box,
    )
except ImportError:  # direct script execution / older import styles
    from lie_fallback import (  # type: ignore
        GreenShapeSolver,
        SimpleCursorPilot,
        detect_client_box as _fallback_detect_box,
    )

ROOT = Path(__file__).resolve().parent.parent
def _lie_ref_root() -> Path:
    """Locate the optional EasyMaple checkout without vendoring it.

    It is not included in this repository because the upstream repository had
    no root LICENSE when this was written.  Users who choose to install it
    locally can put it under ``third_party/easymaple`` or point
    MAPLE_LIE_REF_ROOT at their own checkout.  The historical development
    location is kept as a fallback.
    """
    override = os.environ.get("MAPLE_LIE_REF_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    for candidate in (
        ROOT / "third_party" / "easymaple",
        ROOT / "analysis" / "refs" / "easymaple",
    ):
        if (candidate / "src").is_dir():
            return candidate
    return ROOT / "third_party" / "easymaple"


REF_ROOT = _lie_ref_root()
CAPTURE_DIR = ROOT / "bot" / "captures"

# The game client is 1366x768 logical pixels, captured at 2049x1152 by the
# Windows 150% DPI scale.  This client's lie-detector play-box is 752x501
# logical pixels at (307,116); scaling the frame to 0.94 makes it 707x471,
# inside the public solver's training range (690-770 x 410-480).
SOLVER_SCALE = 0.94
FRAME_W, FRAME_H = round(1366 * SOLVER_SCALE), round(768 * SOLVER_SCALE)

SUCCESS_HSV_LO = (20, 40, 225)
SUCCESS_HSV_HI = (40, 255, 255)
SUCCESS_MIN_PX = 3000
JAIL_DARK_GRAY = 20
JAIL_DARK_FRAC = 0.70
GAMEOVER_MIN_FRAMES = 10
LOST_GRACE = 1.5
MAX_FRAME_ERRORS = 30
DEFAULT_MAX_SECONDS = 45.0

_solver = None
_solver_error: str | None = None
_solver_lock = threading.Lock()
_preload_thread: threading.Thread | None = None
_client_box_adapter_ready = False
_upstream_solver_cls = None
_upstream_import_error: str | None = None

# This client's play-box tan field is bright in the moving phase but dark
# during the countdown.  The upstream detector's V>=115 threshold misses that
# phase, so use a lower brightness floor and find only the large, dense
# rectangle instead of closing the mask (closing fused the box with tan map
# scenery on this client).
_CLIENT_BOX_LO = np.array([8, 45, 50], np.uint8)
_CLIENT_BOX_HI = np.array([33, 210, 255], np.uint8)

# The success dialog's blue message panel (captured from the real 2026-12-15
# 22:37 client recording).  It is matched on a 1366x768-normalised client
# frame; the "确认" button sits at a fixed offset below/right of the panel.
PLAY_W, PLAY_H = 1366, 768
SUCCESS_TEMPLATE_PATH = Path(
    os.environ.get("MAPLE_LIE_SUCCESS_TEMPLATE",
                   str(ROOT / "bot" / "lie_success_dialog.png"))
)
SUCCESS_MATCH_THRESHOLD = 0.60
SUCCESS_BUTTON_OFFSET = (252, 128)
_success_template = None
_success_template_checked = False


def _load_success_template():
    global _success_template, _success_template_checked
    if _success_template_checked:
        return _success_template
    _success_template_checked = True
    try:
        _success_template = cv2.imread(str(SUCCESS_TEMPLATE_PATH),
                                       cv2.IMREAD_COLOR)
    except Exception:
        _success_template = None
    return _success_template


def success_dialog_click_point(frame_rgb):
    """Return the success dialog's 确认 button in 1366x768 logical space.

    The 2026-12-15 recording of a real activation shows a blue message panel
    reading "成功通过测谎仪的测试，谢谢配合。祝你冒险愉快！" with a 确认
    button.  Without clicking that button the character stays blocked behind
    the modal, so the outer controller must dismiss it before resuming.
    """
    template = _load_success_template()
    if template is None:
        return None
    try:
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3:
            return None
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        # Callers pass the RGB frame returned by GameIO.capture(), matching
        # minigame_box_visible's convention.
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if bgr.shape[1] != PLAY_W or bgr.shape[0] != PLAY_H:
            bgr = cv2.resize(bgr, (PLAY_W, PLAY_H), interpolation=cv2.INTER_AREA)
        # Restrict the search to the central area where the dialog appears to
        # avoid matching unrelated blue UI panels elsewhere on the HUD.
        x0, y0, x1, y1 = 300, 180, 1050, 560
        search = bgr[y0:y1, x0:x1]
        res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < SUCCESS_MATCH_THRESHOLD:
            return None
        bx = x0 + max_loc[0] + SUCCESS_BUTTON_OFFSET[0]
        by = y0 + max_loc[1] + SUCCESS_BUTTON_OFFSET[1]
        return float(bx), float(by), float(max_val)
    except Exception:
        return None


def _detect_client_play_box(frame_bgr):
    """Detect the client's 752x501 logical play-box (scaled to solver space).

    The public detector looks for a 690-770 x 410-480 box in a 1366x768 frame,
    but this client draws the box at (307,116,752,501) and darkens it during
    the countdown.  We scale the frame to 1284x722 and search for that single
    large, solid tan rectangle instead.  The return value has the same
    ``(x, y, w, h)`` contract as the upstream function.
    """
    h, w = frame_bgr.shape[:2]
    if h < 200 or w < 300:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _CLIENT_BOX_LO, _CLIENT_BOX_HI)
    roi = np.zeros_like(mask)
    roi[int(h * 0.08):int(h * 0.93), int(w * 0.15):int(w * 0.85)] = 255
    mask = cv2.bitwise_and(mask, roi)
    # Open only: the upstream 25 px closing bridges this box to tan scenery.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if not (0.45 * w <= bw <= 0.65 * w):
            continue
        if not (0.55 * h <= bh <= 0.78 * h):
            continue
        if not (1.20 <= aspect <= 1.90):
            continue
        if fill < 0.75:
            continue
        if best is None or area > best[0]:
            best = (area, (x, y, bw, bh))
    return best[1] if best else None


def _install_client_box_adapter() -> None:
    """Install the client-specific play-box detector before the solver runs."""
    global _client_box_adapter_ready
    if _client_box_adapter_ready:
        return
    if str(REF_ROOT) not in sys.path:
        sys.path.insert(0, str(REF_ROOT))
    from src.easymaple.detection import lie_detector_solver as lds

    # _box_present and refine_box use these module constants, not the
    # detector we replace below; lower the brightness floor in place so the
    # countdown (dark) phase still counts as play-box present.
    try:
        lds.BOX_HSV_LO[2] = min(int(lds.BOX_HSV_LO[2]), int(_CLIENT_BOX_LO[2]))
    except Exception:
        pass
    lds.detect_play_box = _detect_client_play_box
    _client_box_adapter_ready = True


class HybridLieSolver:
    """Use EasyMaple when possible and the dependency-free green tracker when
    the upstream model misses the target.

    The 2026-12-19 failure started in the tan/fading phase.  The upstream
    model returned ``target=None`` for the whole 45 s even though the green
    crosshair was clearly visible.  Keeping the fallback in the same loop
    prevents a late start from turning into a guaranteed failure.
    """

    def __init__(self, primary=None):
        self.primary = primary
        self.fallback = GreenShapeSolver()
        self.box = None
        self.box_center = None
        self.state = "WAIT"
        self.last_source = "none"

    def reset(self) -> None:
        if self.primary is not None:
            try:
                self.primary.reset()
            except Exception:
                pass
        self.fallback.reset()
        self.box = None
        self.box_center = None
        self.state = "WAIT"
        self.last_source = "none"

    def process(self, frame_bgr: np.ndarray, cursor_xy=None, t=None):
        primary_target = None
        primary_state = None
        primary_box = None
        if self.primary is not None:
            try:
                primary_target = self.primary.process(
                    frame_bgr, cursor_xy=cursor_xy, t=t)
                primary_state = getattr(self.primary, "state", None)
                primary_box = getattr(self.primary, "box", None)
            except Exception:
                primary_target = None
                primary_state = None
                primary_box = None
        green_target = self.fallback.process(frame_bgr, cursor_xy=cursor_xy, t=t)
        self.box = primary_box if primary_box is not None else self.fallback.box
        if primary_box is not None and getattr(self.primary, "box_center", None):
            self.box_center = self.primary.box_center
        else:
            self.box_center = self.fallback.box_center
        if primary_target is not None:
            self.last_source = "upstream"
            self.state = primary_state or "TRACK"
            return primary_target
        if green_target is not None:
            self.last_source = "green"
            # Report TRACK so callers treat the acquisition as successful and
            # begin the success-dialog/game-over logic.
            self.state = "TRACK" if self.fallback.state == "TRACK" else "ACQUIRE"
            return green_target
        self.last_source = "none"
        if primary_state is not None:
            self.state = primary_state
        else:
            self.state = self.fallback.state
        return None


def get_lie_solver(log=print):
    """Load (once) and return a solver, with a no-dependency fallback.

    EasyMaple is optional and may be absent.  Previously this raised and the
    live bot could not auto-solve at all; now the green-shape fallback keeps
    the flow alive and the optional motion model is layered on top when it is
    installed.
    """
    global _solver, _solver_error, _upstream_solver_cls, _upstream_import_error
    with _solver_lock:
        if _solver is not None:
            return _solver
        primary = None
        try:
            if str(REF_ROOT) not in sys.path:
                sys.path.insert(0, str(REF_ROOT))
            _install_client_box_adapter()
            from src.easymaple.detection.lie_detector_motion import MotionLieDetectorSolver
            model_path = REF_ROOT / "assets" / "models" / "lie_detector_motion.pt"
            if not model_path.exists():
                raise FileNotFoundError(str(model_path))
            primary = MotionLieDetectorSolver()
            try:
                primary.warm_up()
            except Exception:
                pass
            _upstream_solver_cls = MotionLieDetectorSolver
            log(f"lie detector motion model loaded from {REF_ROOT}")
        except Exception as exc:
            _upstream_import_error = f"{type(exc).__name__}: {exc}"
            primary = None
            log("lie detector motion model unavailable; using green target "
                f"fallback: {_upstream_import_error}")
        _solver = HybridLieSolver(primary)
        return _solver


def preload_lie_solver(log=print) -> None:
    """Warm the Torch model in the background so the 3 s warning is enough."""
    global _preload_thread
    if _preload_thread is not None and _preload_thread.is_alive():
        return

    def work():
        try:
            get_lie_solver(log)
            log("lie detector motion model preloaded")
        except Exception as exc:
            log(f"lie detector model preload failed: {type(exc).__name__}: {exc}")

    _preload_thread = threading.Thread(target=work, daemon=True, name="ld-preload")
    _preload_thread.start()


def _dark_fraction(frame: np.ndarray) -> float:
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[:, :, :3]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray < JAIL_DARK_GRAY))


def _success_banner(frame: np.ndarray, box) -> bool:
    if box is None:
        return False
    x, y, w, h = box
    band = frame[y + int(h * 0.25):y + int(h * 0.75),
                 x + int(w * 0.1):x + int(w * 0.9)]
    if band.size == 0:
        return False
    if band.ndim == 3 and band.shape[2] == 4:
        band = band[:, :, :3]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    return int(cv2.countNonZero(cv2.inRange(hsv, SUCCESS_HSV_LO, SUCCESS_HSV_HI))) > SUCCESS_MIN_PX


def _pilot_steps(now: float, last_step: float | None, dt: float,
                 max_steps: int = 4) -> tuple[int, float]:
    if last_step is None:
        return 1, now
    n = int((now - last_step) / dt + 0.25)
    if n > max_steps:
        return max_steps, now
    return n, last_step + n * dt


def minigame_box_visible(frame_rgb) -> bool:
    """Cheap post-game check: is a tan lie-detector play-box still on screen?

    Used after the solver times out or reports ``no_box`` so the caller does
    not blindly resume normal farming while an unrecognised mini-game is still
    running.  The frame is mapped to the same scaled 1284x722 space as the
    solver.
    """
    try:
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3:
            return False
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if bgr.shape[1] != FRAME_W or bgr.shape[0] != FRAME_H:
            bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        if _fallback_detect_box(bgr) is not None:
            return True
        if str(REF_ROOT) not in sys.path:
            sys.path.insert(0, str(REF_ROOT))
        _install_client_box_adapter()
        from src.easymaple.detection.lie_detector_solver import detect_play_box
        from src.easymaple.detection.lie_detector_motion import BOX_W, BOX_H
        b = detect_play_box(bgr)
        return bool(b is not None and
                    BOX_W[0] <= b[2] <= BOX_W[1] and BOX_H[0] <= b[3] <= BOX_H[1])
    except Exception:
        return False


class _CaptureThread(threading.Thread):
    """Latest-frame screen capture (mss) for the lie detector."""

    def __init__(self, region: dict):
        super().__init__(daemon=True, name="ld-capture")
        self.region = region
        self.cond = threading.Condition()
        self.seq = 0
        self.frame = None
        self.t = 0.0
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.stamps = deque(maxlen=90)

    def run(self) -> None:
        try:
            import mss
            with mss.MSS() as sct:
                while not self.stop_event.is_set():
                    shot = sct.grab(self.region)
                    frame = np.array(shot)
                    t = time.perf_counter()
                    with self.cond:
                        self.seq += 1
                        self.frame = frame
                        self.t = t
                        self.stamps.append(t)
                        self.cond.notify_all()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            with self.cond:
                self.cond.notify_all()

    def wait_new(self, after_seq: int, timeout: float = 0.10):
        with self.cond:
            self.cond.wait_for(
                lambda: self.seq > after_seq or self.error is not None or self.stop_event.is_set(),
                timeout=timeout,
            )
            return self.seq, self.frame, self.t, self.error

    def fps(self) -> float:
        if len(self.stamps) < 2:
            return 0.0
        span = self.stamps[-1] - self.stamps[0]
        return (len(self.stamps) - 1) / span if span > 0 else 0.0

    def stop(self) -> None:
        self.stop_event.set()
        with self.cond:
            self.cond.notify_all()


class LieDetectorRunner:
    """Run the graphic-tracking mini-game and return a structured outcome."""

    def __init__(self, io, log=print, beep=None, capture_dir: Path | None = None):
        self.io = io
        self.log = log
        self.beep = beep or (lambda: None)
        self.capture_dir = capture_dir or CAPTURE_DIR

    def solve(self, max_seconds: float = DEFAULT_MAX_SECONDS) -> dict:
        solver = get_lie_solver(self.log)
        solver.reset()
        try:
            from src.easymaple.detection.lie_detector_solver import CursorPilot
        except Exception:  # optional dependency
            CursorPilot = SimpleCursorPilot

        try:
            self.io.focus(settle=0.12)
        except Exception:
            pass
        self.io.update_rect()
        ox, oy, cw, ch = self.io.client
        if cw <= 0 or ch <= 0:
            return {"outcome": "error", "detail": "invalid client rect"}
        sx, sy = cw / float(FRAME_W), ch / float(FRAME_H)
        region = {"left": ox, "top": oy, "width": cw, "height": ch}

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        evidence_dir = self.capture_dir / f"lie_{stamp}"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        csv_path = evidence_dir / "trace.csv"
        capture = _CaptureThread(region)
        capture.start()

        self.log(f"[LD] solving lie detector; evidence={evidence_dir}")
        captured_frames = 0
        processed = 0
        errors = 0
        consecutive_errors = 0
        reached_track = False
        success_seen = False
        box_seen = False
        last_seen = None
        lost_frames = 0
        dark_hist = deque(maxlen=8)
        pilot = None
        last_step = None
        last_target = None
        last_save = 0.0
        last_focus_check = 0.0
        last_success_check = 0.0
        target_sources = {"upstream": 0, "green": 0, "none": 0}
        target_frames = 0
        last_state = None
        outcome = None
        detail = ""
        raw = None
        deadline = time.monotonic() + max(5.0, max_seconds)
        rows = []
        t0 = time.monotonic()
        try:
            while time.monotonic() < deadline:
                # If another window takes focus, bring the game back.  The
                # capture is a screen grab, so an occluding window would make
                # the whole mini-game unplayable.
                if time.monotonic() - last_focus_check > 1.0:
                    last_focus_check = time.monotonic()
                    try:
                        if not self.io.is_foreground():
                            self.io.focus(settle=0.03)
                    except Exception:
                        pass
                seq, raw, t_shot, err = capture.wait_new(captured_frames, timeout=0.10)
                if err is not None:
                    outcome = "error"
                    detail = f"capture: {err}"
                    break
                if seq <= captured_frames or raw is None:
                    continue
                captured_frames = seq
                try:
                    if raw.ndim == 3 and raw.shape[2] == 4:
                        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                    else:
                        bgr = raw[:, :, :3]
                    if bgr.shape[1] != FRAME_W or bgr.shape[0] != FRAME_H:
                        bgr = cv2.resize(bgr, (FRAME_W, FRAME_H),
                                         interpolation=cv2.INTER_AREA)
                    now = t_shot or time.perf_counter()
                    dark_hist.append(_dark_fraction(bgr))
                    cursor = tuple(pilot.pos) if pilot is not None else None
                    target = solver.process(bgr, cursor_xy=cursor, t=now)
                    source = getattr(solver, "last_source", "none")
                    target_sources[source] = target_sources.get(source, 0) + 1
                    if target is not None:
                        target_frames += 1
                    reached_track = reached_track or solver.state == "TRACK"
                    box = getattr(solver, "box", None)
                    if reached_track and not success_seen and box is not None:
                        success_seen = _success_banner(bgr, box)
                    # The real pass dialog is a blue "success" panel.  Check
                    # it even when the box has just vanished, since the outer
                    # controller cannot resume while that modal is open.
                    if (not success_seen and now - last_success_check >= 0.15
                            and (reached_track or target is not None)):
                        last_success_check = now
                        try:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            if success_dialog_click_point(rgb) is not None:
                                success_seen = True
                                outcome = "completed"
                                detail = "success dialog seen"
                                break
                        except Exception:
                            pass

                    desired = target if target is not None else solver.box_center
                    if desired is not None:
                        box_seen = True
                        last_seen = time.monotonic()
                        lost_frames = 0
                    else:
                        lost_frames += 1

                    if desired is not None and pilot is None:
                        cur = self.io.cursor_pos()
                        if cur is not None:
                            start = ((cur[0] - ox) / sx, (cur[1] - oy) / sy)
                        else:
                            start = desired
                        pilot = CursorPilot(start)
                    if pilot is not None:
                        n, last_step = _pilot_steps(now, last_step, 1.0 / 30.0)
                        for _ in range(n):
                            pilot.step(desired)
                        if n:
                            self.io.move_cursor(ox + pilot.pos[0] * sx,
                                                oy + pilot.pos[1] * sy)

                    last_target = desired
                    processed += 1
                    consecutive_errors = 0
                    rows.append({
                        "elapsed": round(now - (rows[0]["t"] if rows else now), 3),
                        "t": round(now, 4),
                        "state": solver.state,
                        "source": source,
                        "box": str(box),
                        "target": str(None if target is None else (round(target[0], 1), round(target[1], 1))),
                        "desired": str(None if desired is None else (round(desired[0], 1), round(desired[1], 1))),
                        "pilot": str(None if pilot is None else (round(pilot.pos[0], 1), round(pilot.pos[1], 1))),
                        "errors": errors,
                    })
                    mono = time.monotonic()
                    state_changed = solver.state != last_state
                    if state_changed:
                        self.log(f"[LD] state={solver.state} box={box} target={target} desired={desired}")
                        last_state = solver.state
                    if mono - last_save >= 0.45 or state_changed:
                        last_save = mono
                        cv2.imwrite(str(evidence_dir / f"frame_{processed:05d}.jpg"), bgr,
                                    [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                    # Game-over guard copied from the upstream player: only
                    # after tracking started and the box has been gone for
                    # long enough; count frames too, so a capture stall is not
                    # mistaken for game over.
                    if (reached_track and last_seen is not None and
                            lost_frames >= GAMEOVER_MIN_FRAMES and
                            time.monotonic() - last_seen > LOST_GRACE):
                        outcome = "failed" if (len(dark_hist) >= 4 and
                                               float(np.median(dark_hist)) > JAIL_DARK_FRAC and
                                               not success_seen) else "completed"
                        detail = f"box gone; reached_track={reached_track}; success_banner={success_seen}"
                        break
                    # The failed round leaves a dark jail/aftermath screen.
                    # The historical code only noticed this after the 45 s
                    # deadline; stop early and record the concrete cause.
                    if (len(dark_hist) >= 6 and
                            float(np.median(dark_hist)) > JAIL_DARK_FRAC and
                            getattr(solver, "box", None) is None and
                            not success_seen and not reached_track):
                        outcome = "failed"
                        detail = "dark aftermath before target acquisition"
                        break
                except Exception as exc:
                    errors += 1
                    consecutive_errors += 1
                    if errors <= 3:
                        self.log(f"[LD] frame failed: {type(exc).__name__}: {exc}")
                    if consecutive_errors >= MAX_FRAME_ERRORS:
                        outcome = "error"
                        detail = f"persistent frame errors: {type(exc).__name__}: {exc}"
                        break
        finally:
            capture.stop()
            try:
                capture.join(timeout=1.0)
            except Exception:
                pass

        if outcome is None:
            if success_seen:
                outcome = "completed"
                detail = "success banner seen"
            elif len(dark_hist) >= 4 and float(np.median(dark_hist)) > JAIL_DARK_FRAC:
                outcome = "failed"
                detail = "dark aftermath"
            elif not box_seen:
                outcome = "no_box"
                detail = "play-box never detected"
            else:
                outcome = "timeout"
                detail = "max seconds reached while mini-game still unresolved"

        # Persist a compact frame log for post-mortem / future tuning.
        try:
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                if rows:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
        except Exception:
            pass
        # Save the last (or one) processed frame for quick inspection.
        try:
            if raw is not None:
                if raw.ndim == 3 and raw.shape[2] == 4:
                    bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                else:
                    bgr = raw[:, :, :3]
                if bgr.shape[1] != FRAME_W or bgr.shape[0] != FRAME_H:
                    bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(evidence_dir / "final.jpg"), bgr)
        except Exception:
            pass
        dur = time.monotonic() - t0
        failure_reason = ""
        if outcome != "completed":
            if outcome == "failed" and target_frames == 0:
                failure_reason = (
                    "no target acquired: the motion model and the green "
                    "fallback both returned None (solver likely started "
                    "after the white countdown/fading acquisition window)")
            elif outcome == "failed":
                failure_reason = (
                    "target was acquired but tracking was lost; the round "
                    "ended in the dark jail/aftermath screen")
            elif outcome == "no_box":
                failure_reason = "play-box was never detected"
            elif outcome == "timeout":
                failure_reason = (
                    "the mini-game stayed unresolved until the 45 s deadline")
            else:
                failure_reason = detail or outcome
        result = {
            "outcome": outcome,
            "detail": detail,
            "failure_reason": failure_reason,
            "reached_track": reached_track,
            "success_seen": success_seen,
            "frames": processed,
            "target_frames": target_frames,
            "target_sources": target_sources,
            "upstream_model": bool(getattr(solver, "primary", None) is not None),
            "upstream_import_error": _upstream_import_error,
            "capture_fps": round(capture.fps(), 1),
            "elapsed": round(dur, 2),
            "errors": errors,
            "evidence_dir": str(evidence_dir),
        }
        # Persist a machine-readable diagnostic alongside the frames.  Keep a
        # copy under bot/lie_reports so failures remain discoverable even after
        # capture directories are pruned.
        try:
            report_path = evidence_dir / "report.json"
            report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
            if outcome != "completed":
                reports = ROOT / "bot" / "lie_reports"
                reports.mkdir(parents=True, exist_ok=True)
                (reports / f"{stamp}_{outcome}.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8")
        except Exception:
            pass
        self.log(f"[LD] outcome={outcome} detail={detail} frames={processed} "
                 f"fps={result['capture_fps']} track={reached_track} "
                 f"success={success_seen} sources={target_sources}")
        if failure_reason:
            self.log(f"[LD] failure_reason={failure_reason}")
        try:
            self.beep()
        except Exception:
            pass
        return result
