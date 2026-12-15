"""Create the user-specific grayscale nameplate template.

The bot finds the player's character by template-matching the name text under
the character.  That text contains the player's character name, so it is not
shipped with the repository.  Run this tool while the game is running, or pass
an existing screenshot with ``--image``.  Only the name text should be
selected; do not include the character sprite or other UI.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPECTED_CLIENT = (2049, 1152)


def _capture_client():
    from bot.winio import GameIO

    io = GameIO()
    image = io.capture(focus=True)
    rect = io.client
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return rect, bgr


def _parse_roi(value: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in value.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h")
    return parts[0], parts[1], parts[2], parts[3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", help="use an existing screenshot instead of the live game")
    ap.add_argument("--output", default=str(ROOT / "bot" / "nameplate.png"),
                    help="destination template (default: bot/nameplate.png)")
    ap.add_argument("--roi", type=_parse_roi,
                    help="non-interactive crop x,y,w,h in screenshot pixels")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="seconds before capturing the live client (default 3)")
    args = ap.parse_args()

    if args.image:
        bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"Could not read screenshot: {args.image}", file=sys.stderr)
            return 1
        source = f"image {args.image}"
    else:
        print("Switch to the game now. Capturing the game client in "
              f"{max(0.0, args.delay):.1f}s...")
        time.sleep(max(0.0, args.delay))
        try:
            rect, bgr = _capture_client()
        except Exception as exc:
            print(f"Could not capture the game client: {exc}", file=sys.stderr)
            print("Start the game first, or pass --image with a screenshot.",
                  file=sys.stderr)
            return 1
        source = f"game client at {rect}"

    height, width = bgr.shape[:2]
    if (width, height) != EXPECTED_CLIENT:
        print(f"WARNING: capture is {width}x{height}; the shipped HUD/template "
              f"coordinates are calibrated for {EXPECTED_CLIENT[0]}x"
              f"{EXPECTED_CLIENT[1]} (1366x768 logical at 150% DPI).",
              file=sys.stderr)

    if args.roi:
        x, y, w, h = args.roi
    else:
        scale = min(1.0, 1400.0 / width, 900.0 / height)
        display = cv2.resize(
            bgr, (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        window = "Select only the character nameplate text, then press ENTER"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(window, display)
        cv2.waitKey(100)
        print("Drag a box around the character's NAME TEXT. Press ENTER to "
              "accept, C or ESC to cancel.")
        selection = cv2.selectROI(window, display, showCrosshair=True,
                                  fromCenter=False)
        cv2.destroyAllWindows()
        sx, sy, sw, sh = [int(round(v)) for v in selection]
        if sw <= 0 or sh <= 0:
            print("Selection cancelled.", file=sys.stderr)
            return 1
        x, y, w, h = (int(round(sx / scale)), int(round(sy / scale)),
                      int(round(sw / scale)), int(round(sh / scale)))

    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        print(f"Invalid crop ({x},{y},{w},{h}) for image {width}x{height}.",
              file=sys.stderr)
        return 1
    if w < 12 or h < 6:
        print("The crop is too small. Select the full name text.", file=sys.stderr)
        return 1

    crop = bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), gray):
        print(f"Could not write {output}", file=sys.stderr)
        return 1
    print(f"Wrote {output} ({gray.shape[1]}x{gray.shape[0]}) from {source}.")
    print("If the bot cannot find the character, crop a tighter, cleaner "
          "nameplate area (white name text on its dark background).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
