"""Data and Windows helpers for the control-room panel.

Kept free of Tkinter so these helpers can be imported and tested without
opening a window.  All access is read-only except for explicit RPC calls or
helper subprocesses started by the UI's action workers.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_URL = "http://127.0.0.1:8766"
TOKEN_FILE = ROOT / "bot" / "admin_token.txt"
STOP_FILE = ROOT / "bot" / "STOP"
LIVE_STATUS_FILE = ROOT / "bot" / "live_status.json"
LOG_DIR = ROOT / "bot" / "logs"
GAME_TITLE = "冒险岛怀旧服"
GAME_CLASS = "UnityWndClass"
EXPECTED_CLIENT = (2049, 1152)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)

user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.FindWindowW.restype = wintypes.HWND
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND,
                                             ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD,
                                     wintypes.BOOL]
user32.AttachThreadInput.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
kernel32.GetCurrentThreadId.restype = wintypes.DWORD

dwmapi.DwmSetWindowAttribute.argtypes = [
    wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
]
dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
dwmapi.DwmGetWindowAttribute.argtypes = [
    wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
]
dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long


class BridgeError(RuntimeError):
    """Raised when the localhost administrator bridge cannot serve a request."""


def enable_dpi_awareness() -> None:
    """Make Win32 and Tk use physical pixels at the current Windows DPI."""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(1)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def set_app_user_model_id(app_id: str) -> None:
    try:
        ctypes.WinDLL("shell32").SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def current_dpi() -> int:
    try:
        dpi = int(user32.GetDpiForSystem())
        return dpi if dpi >= 96 else 96
    except Exception:
        return 96


def _colorref(value: str) -> int:
    raw = value.lstrip("#")
    red, green, blue = (int(raw[i:i + 2], 16) for i in (0, 2, 4))
    return red | (green << 8) | (blue << 16)


def darken_titlebar(hwnd: int, *, caption: str | None = None,
                    text: str | None = None, border: str | None = None) -> bool:
    """Enable the dark native title bar and optionally match the UI palette.

    Caption/text/border attributes are Windows 11 features; failures on older
    builds are ignored so the window still gets the dark-mode title bar.
    """
    value = ctypes.c_int(1)
    applied = False
    for attribute in (20, 19):
        try:
            result = dwmapi.DwmSetWindowAttribute(
                hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value)
            )
        except Exception:
            break
        if result == 0:
            applied = True
            break
    for attribute, colour in ((35, caption), (36, text), (34, border)):
        if colour is None:
            continue
        try:
            packed = ctypes.c_int(_colorref(colour))
            dwmapi.DwmSetWindowAttribute(
                hwnd, attribute, ctypes.byref(packed), ctypes.sizeof(packed)
            )
        except Exception:
            pass
    return applied


def detect_game_window() -> dict | None:
    hwnd = user32.FindWindowW(GAME_CLASS, GAME_TITLE)
    if not hwnd:
        hwnd = user32.FindWindowW(None, GAME_TITLE)
    if not hwnd:
        return None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width = max(0, rect.right - rect.left)
    height = max(0, rect.bottom - rect.top)
    return {
        "hwnd": int(hwnd),
        "width": width,
        "height": height,
        "visible": bool(user32.IsWindowVisible(hwnd)),
        "minimized": bool(user32.IsIconic(hwnd)),
        "foreground": user32.GetForegroundWindow() == hwnd,
        "expected": (width, height) == EXPECTED_CLIENT,
    }


def focus_window(hwnd: int) -> bool:
    if not hwnd:
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    current_thread = kernel32.GetCurrentThreadId()
    foreground = user32.GetForegroundWindow()
    foreground_thread = (
        user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    )
    target_thread = user32.GetWindowThreadProcessId(hwnd, None)
    attached = []
    try:
        for thread_id in {foreground_thread, target_thread}:
            if thread_id and thread_id != current_thread:
                if user32.AttachThreadInput(current_thread, thread_id, True):
                    attached.append(thread_id)
        user32.BringWindowToTop(hwnd)
        result = bool(user32.SetForegroundWindow(hwnd))
    finally:
        for thread_id in attached:
            user32.AttachThreadInput(current_thread, thread_id, False)
    return result


def focus_game_window() -> bool:
    info = detect_game_window()
    return focus_window(info["hwnd"]) if info else False


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not hwnd or not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def visible_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return the DWM-visible frame (excludes the invisible drop shadow)."""
    rect = wintypes.RECT()
    try:
        result = dwmapi.DwmGetWindowAttribute(
            hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)
        )
    except Exception:
        result = -1
    if result != 0:
        return window_rect(hwnd)
    return rect.left, rect.top, rect.right, rect.bottom


def bridge_rpc(cmd: str, *, timeout: float = 2.0, **payload) -> dict:
    try:
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BridgeError("管理员桥尚未启动（找不到 token 文件）") from exc
    body = json.dumps({"cmd": cmd, **payload}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        BRIDGE_URL + "/rpc",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "X-Token": token},
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            data = json.loads(exc.read().decode("utf-8"))
        except Exception:
            data = {}
        raise BridgeError(data.get("error") or f"HTTP {exc.code}") from exc
    except Exception as exc:
        raise BridgeError(str(exc)) from exc
    if not data.get("ok"):
        raise BridgeError(data.get("error") or "管理员桥返回失败")
    return data


def bridge_snapshot(timeout: float = 1.5) -> dict:
    if not TOKEN_FILE.is_file():
        return {"online": False, "pid": None, "jobs": [],
                "error": "管理员桥尚未启动"}
    try:
        ping = bridge_rpc("ping", timeout=timeout)
        listing = bridge_rpc("list", timeout=timeout)
    except BridgeError as exc:
        return {"online": False, "pid": None, "jobs": [], "error": str(exc)}
    return {
        "online": True,
        "pid": ping.get("pid"),
        "jobs": listing.get("jobs", []),
        "error": "",
    }


def launch_admin_bridge(timeout: float = 90.0) -> tuple[int, str]:
    script = ROOT / "bot" / "admin_launch.ps1"
    if not script.is_file():
        return 1, f"missing {script}"
    command = [
        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(script),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            command, cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired:
        return 1, "启动管理员桥超时；请检查 UAC 提示是否被取消。"
    except OSError as exc:
        return 1, str(exc)
    output = "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part and part.strip()
    )
    return result.returncode, output


def run_check_setup(timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-u", str(ROOT / "tools" / "check_setup.py")],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def solver_status() -> dict:
    override = os.environ.get("MAPLE_LIE_REF_ROOT", "").strip()
    if override:
        ref = Path(override).expanduser()
    else:
        ref = ROOT / "third_party" / "easymaple"
        for candidate in (ref, ROOT / "analysis" / "refs" / "easymaple"):
            if (candidate / "src").is_dir():
                ref = candidate
                break
    has_source = (ref / "src" / "easymaple" / "detection").is_dir()
    model = ref / "assets" / "models" / "lie_detector_motion.pt"
    if not has_source:
        return {"state": "missing", "root": str(ref)}
    if not model.is_file():
        return {"state": "missing_model", "root": str(ref)}
    try:
        has_torch = importlib.util.find_spec("torch") is not None
    except Exception:
        has_torch = False
    if not has_torch:
        return {"state": "no_torch", "root": str(ref)}
    return {"state": "ready", "root": str(ref)}


def read_live_status() -> dict | None:
    try:
        status = json.loads(LIVE_STATUS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    timestamp = status.get("time")
    age = None
    if timestamp:
        try:
            age = max(0.0, (datetime.now() - datetime.fromisoformat(timestamp)).total_seconds())
        except (TypeError, ValueError):
            age = None
    if age is None:
        try:
            age = max(0.0, time.time() - LIVE_STATUS_FILE.stat().st_mtime)
        except OSError:
            age = None
    status["_age"] = age
    return status


def tail_log_file(path: str | os.PathLike, max_bytes: int = 200_000,
                  max_lines: int = 80) -> list[str]:
    try:
        file_path = Path(path)
        size = file_path.stat().st_size
        with file_path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(-max_bytes, os.SEEK_END)
            raw = handle.read()
    except OSError:
        return []
    if size > max_bytes and raw:
        # We entered the file at an arbitrary byte offset; the first segment
        # is probably part of a line.  Drop it rather than show a chopped line.
        raw = raw.split(b"\n", 1)[1] if b"\n" in raw else b""
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return lines


def format_duration(seconds) -> str:
    if seconds is None:
        return "—"
    try:
        value = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return "—"
    if value < 60:
        return f"{value}s"
    minutes, remainder = divmod(value, 60)
    if minutes < 60:
        return f"{minutes}m {remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def format_clock(epoch) -> str:
    try:
        return datetime.fromtimestamp(float(epoch)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return "—"


def format_short_clock(epoch) -> str:
    try:
        return datetime.fromtimestamp(float(epoch)).strftime("%H:%M")
    except (TypeError, ValueError, OSError):
        return "—"


_STATE_LABELS = {
    "attack": "战斗中",
    "approach": "接近目标",
    "patrol": "巡逻",
    "wait": "等待",
    "stand": "起身",
    "drink_hp": "喝红药",
    "drink_mp": "喝蓝药",
    "sit": "坐下恢复",
    "evade": "规避危险",
    "drop_down": "下跳",
    "leave_pipe": "离开管道",
    "buff_defense": "补防御",
    "loot_sweep": "定时拾取",
    "accept_party": "接受组队",
    "chat_reply": "自动回复",
    "stop": "停止",
    "starting": "启动中",
}

_RL_ACTION_LABELS = {
    "noop": "待机",
    "left": "左移",
    "right": "右移",
    "up": "上/爬",
    "down": "下",
    "jump": "跳",
    "normal_attack_hold": "普攻持续",
    "normal_attack_tap": "普攻单击",
    "strong_attack_hold": "强攻持续",
    "strong_attack_tap": "强攻单击",
    "group_attack_hold": "群攻持续",
    "group_attack_tap": "群攻单击",
    "pickup": "拾取 Z",
    "pickup_burst": "连续拾取",
}

_FLOOR_LABELS = {
    "third": "第三层",
    "second": "第二层",
    "top": "顶层",
    "ground": "地面",
    "ground_left": "左侧地面",
    "ground_mid": "中央地面",
    "ground_middle": "中央地面",
    "ground_right": "右侧地面",
    "pipe_right": "右侧管道",
}


def state_label(kind) -> str:
    if not kind:
        return "—"
    text = str(kind)
    if text.startswith("rl:"):
        return "RL·" + _RL_ACTION_LABELS.get(text[3:], text[3:])
    return _STATE_LABELS.get(str(kind), str(kind))


def floor_label(floor) -> str:
    if not floor:
        return "—"
    return _FLOOR_LABELS.get(str(floor), str(floor))


def demo_snapshot(base_time: float | None = None) -> dict:
    """A clearly-labelled preview state with no bridge, game or file reads."""
    now = time.time()
    base_time = base_time or now
    jobs = [
        {"id": 8, "pid": 48210, "script": "bot/run_bot.py", "name": "run_bot",
         "running": True, "exit_code": None, "log": "demo", "started": base_time - 14342.0},
        {"id": 7, "pid": 45792, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 0, "log": "demo", "started": base_time - 22800.0},
        {"id": 6, "pid": 42611, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 0, "log": "demo", "started": base_time - 26200.0},
        {"id": 5, "pid": 41276, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 2, "log": "demo", "started": base_time - 28600.0},
        {"id": 4, "pid": 39105, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 0, "log": "demo", "started": base_time - 31000.0},
        {"id": 3, "pid": 36840, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 2, "log": "demo", "started": base_time - 33400.0},
        {"id": 2, "pid": 34321, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 0, "log": "demo", "started": base_time - 35800.0},
        {"id": 1, "pid": 32117, "script": "bot/run_bot.py", "name": "run_bot",
         "running": False, "exit_code": 2, "log": "demo", "started": base_time - 38200.0},
    ]
    live = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "running_for": (now - base_time) + 14342.0,
        "state": "attack", "reason": "basic attack nearest same-floor monster",
        "floor": "third", "hp": 78, "mp": 61, "exp": 12.4,
        "same_floor_targets": 2, "attacks": 10241, "pickup_taps": 12830,
        "skill_held": "X", "hold_skills": True, "sitting": False,
        "potions_exhausted": False, "blue_potions_exhausted": False,
        "_age": 0.3,
    }
    recent = [
        "pickup burst #1: 6 short Z taps",
        "skill X held; attacking same-floor targets",
        "pickup burst #2: 6 short Z taps",
        "travel: reached second floor",
        "pickup burst #3: 6 short Z taps",
        "skill C held; attacking same-floor targets",
        "pickup burst #4: 6 short Z taps",
        "skill X held; attacking same-floor targets",
        "pickup burst #2: 6 short Z taps",
        "travel: reached second floor",
        "skill X held; attacking same-floor targets",
        "pickup burst #3: 6 short Z taps",
        "LIE DETECTOR DETECTED - handing to auto-solver",
        "lie detector attempt 1: outcome=completed detail=box gone",
        "normal map confirmed; resuming automation",
        "travel: reached third floor",
        "pickup burst #4: 6 short Z taps",
        "skill C held; attacking same-floor targets",
        "pickup burst #5: 6 short Z taps",
        "pickup burst #6: 6 short Z taps",
        "floor dwell target reached; switching floor",
        "travel: reached second floor",
        "pickup burst #1: 6 short Z taps",
        "skill X held; attacking same-floor targets",
        "pickup burst #2: 6 short Z taps",
        "pickup burst #3: 6 short Z taps",
        "skill C held; attacking same-floor targets",
        "pickup burst #4: 6 short Z taps",
        "floor dwell target reached; switching floor",
        "travel: reached third floor",
        "pickup burst #5: 6 short Z taps",
        "pickup burst #6: 6 short Z taps",
        "attack: basic attack nearest same-floor monster",
        "pickup burst #1: 6 short Z taps",
    ]
    start_display = datetime.fromtimestamp(base_time - 14342.0).strftime("%H:%M:%S")
    log_lines = [
        f"{start_display} live bot started on third: hp=92 mp=74 exp=12.40%",
    ]
    for index, message in enumerate(recent):
        offset = -3600 + index * 100
        stamp = datetime.fromtimestamp(base_time + offset).strftime("%H:%M:%S")
        log_lines.append(f"{stamp} {message}")
    return {
        "bridge": {"online": True, "pid": 48210, "jobs": jobs, "error": ""},
        "game": {"hwnd": 0, "width": 2049, "height": 1152, "visible": True,
                 "minimized": False, "foreground": True, "expected": True},
        "live": live,
        "jobs": jobs,
        "assets": {"nameplate": True, "templates": True},
        "solver": {"state": "ready", "root": ""},
        "logs": log_lines,
    }
