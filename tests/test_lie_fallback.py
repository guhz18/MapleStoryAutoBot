from pathlib import Path

import cv2
import numpy as np

from bot.lie_fallback import detect_client_box, find_green_target, GreenShapeSolver
from bot.warning_dialog import warning_dialog_point


ROOT = Path(__file__).resolve().parent.parent


def _tan_frame(with_target: bool = True) -> np.ndarray:
    """Build a 1284x722 frame containing a detectable play box."""
    frame = np.full((722, 1284, 3), 40, np.uint8)
    hsv = np.zeros((450, 650, 3), np.uint8)
    hsv[:] = (20, 100, 200)
    box = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    frame[136:136 + 450, 317:317 + 650] = box
    if with_target:
        # Green crosshair inside the play box.
        c = cv2.cvtColor(np.uint8([[[70, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.rectangle(frame, (620, 330), (660, 370), tuple(int(v) for v in c), -1)
        cv2.rectangle(frame, (610, 347), (670, 353), (255, 255, 255), -1)
        cv2.rectangle(frame, (637, 320), (643, 380), (255, 255, 255), -1)
    return frame


def test_tan_box_and_green_target_are_detected():
    frame = _tan_frame()
    box = detect_client_box(frame)
    assert box is not None
    x, y, w, h = box
    assert w > 500 and h > 300
    target = find_green_target(frame, box)
    assert target is not None
    assert 610 < target[0] < 670
    assert 320 < target[1] < 380


def test_green_solver_predicts_through_fade():
    solver = GreenShapeSolver()
    frame = _tan_frame()
    target = solver.process(frame, t=1.0)
    assert target is not None
    assert solver.state == "TRACK"
    faded = _tan_frame(with_target=False)
    predicted = solver.process(faded, t=1.2)
    assert predicted is not None
    assert solver.state == "TRACK"
    # After the short grace window it must drop back to acquisition.
    assert solver.process(faded, t=3.0) is None


def test_hybrid_uses_green_when_primary_returns_none():
    from bot.lie_handler import HybridLieSolver

    class _MissingPrimary:
        box = None
        box_center = None
        state = "ACQUIRE"

        def reset(self):
            return None

        def process(self, *args, **kwargs):
            return None

    solver = HybridLieSolver(_MissingPrimary())
    target = solver.process(_tan_frame(), t=1.0)
    assert target is not None
    assert solver.last_source == "green"
    assert solver.state == "TRACK"


def test_warning_dialog_template_click_point():
    template = cv2.cvtColor(
        cv2.imread(str(ROOT / "bot" / "warning_dialog.png")), cv2.COLOR_BGR2RGB
    )
    frame = np.zeros((768, 1366, 3), np.uint8)
    h, w = template.shape[:2]
    frame[319:319 + h, 548:548 + w] = template
    point = warning_dialog_point(frame)
    assert point is not None
    x, y, score = point
    assert score > 0.95
    assert abs(x - 801) < 4
    assert abs(y - 442) < 4


def test_warning_dialog_absent_on_plain_frame():
    frame = np.full((768, 1366, 3), 90, np.uint8)
    assert warning_dialog_point(frame) is None
