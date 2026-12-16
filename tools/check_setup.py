"""Preflight check for the bot's runtime environment and assets."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ok = True

    def line(okay: bool | None, message: str) -> None:
        nonlocal ok
        tag = "[ OK ]" if okay is True else ("[WARN]" if okay is None else "[FAIL]")
        print(f"{tag} {message}")
        if okay is False:
            ok = False

    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        line(False, f"Python {sys.version_info.major}.{sys.version_info.minor}; "
                    "use Python 3.10-3.12 (EasyMaple requires <3.13).")
    else:
        line(True, f"Python {sys.version.split()[0]}")

    for module_name, label in (("cv2", "OpenCV"), ("numpy", "NumPy"),
                               ("PIL", "Pillow"), ("mss", "mss")):
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            line(True, f"{label} {version}")
        except Exception as exc:
            line(False, f"{label} is not importable: {exc}")

    for module_name, label in (
        ("rapidocr_onnxruntime", "RapidOCR (nearby-chat OCR)"),
        ("winrt.windows.media.ocr", "Windows OCR (party-invite detection)"),
    ):
        try:
            importlib.import_module(module_name)
            line(True, label)
        except Exception as exc:
            line(None, f"{label} is not importable ({exc}); "
                       "chat/party automation will be disabled until requirements are installed")

    for rel in ("bot/lie_detector.png", "bot/lie_success_dialog.png",
                "bot/nameplate.png"):
        path = ROOT / rel
        if path.is_file():
            line(True, f"asset {rel}")
        else:
            line(False, f"missing asset {rel}")
            if rel.endswith("nameplate.png"):
                line(None, "create it with: .\\.venv\\Scripts\\python.exe "
                           "tools\\capture_nameplate.py")

    try:
        from bot import lie_handler

        ref = lie_handler.REF_ROOT
        if (ref / "src").is_dir():
            line(None, f"optional EasyMaple checkout found at {ref}; "
                       "its license status must be checked by the user")
        else:
            line(None, f"optional EasyMaple checkout not found at {ref}; "
                       "lie-detector auto-solver is unavailable until installed")
        try:
            import torch

            line(True, f"PyTorch {torch.__version__}")
        except Exception as exc:
            line(None, f"PyTorch not importable ({exc}); needed for the "
                       "optional lie-detector solver")
    except Exception as exc:
        line(None, f"could not inspect the optional lie-detector setup: {exc}")

    try:
        from bot.winio import GameIO, user32

        io = GameIO()
        _x, _y, width, height = io.client
        if (width, height) == (2049, 1152):
            line(True, f"game client found, target capture size {width}x{height}")
        elif user32.IsIconic(io.hwnd):
            line(False, "game window is minimized; restore it and run the check again")
        else:
            line(False, f"game client is {width}x{height}, expected 2049x1152 "
                        "(1366x768 at 150% DPI)")
    except Exception as exc:
        line(False, f"game window not found: {exc}")

    print("Setup check:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
