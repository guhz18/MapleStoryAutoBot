"""Low-level Win32 input/screen helpers for the MapleStory bot.

The game runs elevated while this process usually runs at medium integrity.
SendInput still reaches the Unity window when it is in the foreground; we just
have to make sure it really is the foreground window before every burst.
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from typing import Iterable

from PIL import ImageGrab

from bot.panel_state import PANEL_MUTEX_NAME

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

user32.GetForegroundWindow.restype = wintypes.HWND
user32.FindWindowW.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.SwitchToThisWindow.argtypes = [wintypes.HWND, wintypes.BOOL]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
user32.AttachThreadInput.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT
user32.SendInput.argtypes = [wintypes.UINT, ctypes.c_void_p, ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
kernel32.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.OpenMutexW.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


def named_mutex_exists(name: str) -> bool:
    """Return True if the named local mutex currently exists."""
    handle = kernel32.OpenMutexW(0x00100000, False, name)  # SYNCHRONIZE
    if not handle:
        return False
    kernel32.CloseHandle(handle)
    return True


def control_panel_open() -> bool:
    """True while the Night Orchard control panel is open in this session."""
    return named_mutex_exists(PANEL_MUTEX_NAME)

GAME_TITLE = "冒险岛怀旧服"
GAME_CLASS = "UnityWndClass"

# Virtual-key codes (the in-game keyboard settings currently use these).
VK = {
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
    "escape": 0x1B, "enter": 0x0D, "space": 0x20,
    "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "pgup": 0x21, "pgdn": 0x22, "x": 0x58,
    "=": 0xBB, "-": 0xBD,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}
for _c in "abcdefghijklmnopqrstuvwyz":
    VK[_c] = ord(_c.upper())
for _d in "0123456789":
    VK[_d] = ord(_d)

_EXTENDED = {
    VK["left"], VK["up"], VK["right"], VK["down"],
    VK["insert"], VK["delete"], VK["home"], VK["end"], VK["pgup"], VK["pgdn"],
}

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("_pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", INPUTUNION)]


def find_game_window() -> int:
    hwnd = user32.FindWindowW(GAME_CLASS, GAME_TITLE)
    if hwnd:
        return int(hwnd)
    # Fallback: find any titled top-level game window.
    found = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(h, _):
        if user32.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(h, buf, 256)
            if buf.value == GAME_TITLE:
                found.append(int(h))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return found[0] if found else 0


class GameIO:
    def __init__(self, hwnd: int | None = None):
        self.hwnd = hwnd or find_game_window()
        if not self.hwnd:
            raise RuntimeError("game window not found")
        self._last_focus = 0.0
        self.update_rect()

    def update_rect(self):
        r = wintypes.RECT()
        pt = wintypes.POINT(0, 0)
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        self.client = (int(pt.x), int(pt.y), int(r.right), int(r.bottom))
        return self.client

    def ensure_window_on_screen(self) -> bool:
        """Recenter the game window if it is (partly) off the work area.

        Returns True when the window was moved.  Used by the opt-in RL
        training modes so a previously dragged-off-screen client can be
        captured again; normal legacy runs do not call this automatically.
        """
        work = wintypes.RECT()
        if not user32.SystemParametersInfoW(48, 0, ctypes.byref(work), 0):
            return False
        rect = wintypes.RECT()
        if not user32.GetWindowRect(self.hwnd, ctypes.byref(rect)):
            return False
        if (rect.left >= work.left and rect.top >= work.top and
                rect.right <= work.right and rect.bottom <= work.bottom):
            self.update_rect()
            return False
        width = max(1, rect.right - rect.left)
        height = max(1, rect.bottom - rect.top)
        x = work.left + max(0, (work.right - work.left - width) // 2)
        y = work.top + max(0, (work.bottom - work.top - height) // 2)
        if user32.IsIconic(self.hwnd):
            user32.ShowWindow(self.hwnd, 9)
        SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x1, 0x4, 0x10, 0x40
        moved = bool(user32.SetWindowPos(
            self.hwnd, 0, x, y, 0, 0,
            SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        ))
        # Give the client one frame at the new position before any capture;
        # capturing immediately after a cross-screen move can return black.
        if moved:
            time.sleep(0.25)
        self.update_rect()
        return moved

    def is_foreground(self) -> bool:
        fg = user32.GetForegroundWindow()
        if fg == self.hwnd:
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(self.hwnd, ctypes.byref(pid))
        fpid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(fg, ctypes.byref(fpid))
        return bool(pid.value and fpid.value == pid.value)

    @staticmethod
    def _foreground_class_title() -> tuple[str, str]:
        fg = user32.GetForegroundWindow()
        if not fg:
            return "", ""
        cls = ctypes.create_unicode_buffer(128)
        title = ctypes.create_unicode_buffer(512)
        user32.GetClassNameW(fg, cls, 128)
        user32.GetWindowTextW(fg, title, 512)
        return cls.value, title.value

    def _dismiss_blocking_flyout(self) -> bool:
        """Dismiss a Windows quick-settings/action-center flyout.

        These UWP flyouts (ShellExperienceHost) are foreground windows that
        reject SetForegroundWindow from the game's controller.  Escape closes
        them; they are not game dialogs, so the game never sees that key.
        """
        if self.is_foreground():
            return False
        cls, title = self._foreground_class_title()
        if not cls:
            return False
        normalized = title.strip().lower()
        known = {"快速设置", "快速設定", "操作中心", "通知中心",
                 "quick settings", "action center", "notifications"}
        if cls == "Windows.UI.Core.CoreWindow" or normalized in known:
            self.tap("escape", 0.05, 0.18)
            time.sleep(0.12)
            return True
        return False

    def focus(self, settle: float = 0.05) -> None:
        if user32.IsIconic(self.hwnd):
            user32.ShowWindow(self.hwnd, 9)
            time.sleep(0.3)
        for _ in range(3):
            if self.is_foreground():
                break
            self._dismiss_blocking_flyout()
            if self.is_foreground():
                break
            if user32.IsIconic(self.hwnd):
                user32.ShowWindow(self.hwnd, 9)
                time.sleep(0.2)
            # SwitchToThisWindow handles most focus changes.  When another
            # app currently owns the foreground, Windows' foreground lock
            # rejects SetForegroundWindow unless we attach to its thread.
            user32.SwitchToThisWindow(self.hwnd, True)
            time.sleep(0.08)
            if not self.is_foreground():
                fg = user32.GetForegroundWindow()
                fg_thread = user32.GetWindowThreadProcessId(fg, None)
                cur_thread = kernel32.GetCurrentThreadId()
                user32.AttachThreadInput(cur_thread, fg_thread, True)
                try:
                    user32.BringWindowToTop(self.hwnd)
                    user32.SetForegroundWindow(self.hwnd)
                finally:
                    user32.AttachThreadInput(cur_thread, fg_thread, False)
            for _ in range(20):
                if self.is_foreground():
                    break
                time.sleep(0.01)
        if settle:
            time.sleep(settle)
        self._last_focus = time.time()

    def ensure_foreground(self, timeout: float = 2.0) -> bool:
        """Try to bring the game back, retrying through focus changes."""
        deadline = time.time() + max(0.0, timeout)
        while True:
            if self.is_foreground():
                return True
            self.focus(settle=0.02)
            if self.is_foreground():
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.05)

    def capture(self, focus: bool = True):
        if focus and (not self.is_foreground() or time.time() - self._last_focus > 2.0):
            self.focus()
        self.update_rect()
        x, y, w, h = self.client
        return ImageGrab.grab(bbox=(x, y, x + w, y + h))

    # ------------------------------------------------------------------ input
    def _key_event(self, vk: int, up: bool = False) -> None:
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = 0
        if vk in _EXTENDED:
            flags |= 0x1
        if up:
            flags |= 0x2
        inp = INPUT()
        inp.type = 1
        inp.ki = KEYBDINPUT(vk, scan, flags, 0, None)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            raise OSError(f"SendInput failed ({ctypes.get_last_error()}) for vk={vk}")

    def key_down(self, key: str) -> None:
        self._key_event(VK[key], False)

    def key_up(self, key: str) -> None:
        self._key_event(VK[key], True)

    def tap(self, key: str, duration: float = 0.06, settle: float = 0.0) -> None:
        self.key_down(key)
        time.sleep(duration)
        self.key_up(key)
        if settle:
            time.sleep(settle)

    def tap_many(self, keys: Iterable[str], gap: float = 0.04) -> None:
        for k in keys:
            self.tap(k, 0.05, gap)

    def _unicode_key_event(self, code_unit: int, up: bool = False) -> None:
        flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if up else 0)
        inp = INPUT()
        inp.type = 1
        inp.ki = KEYBDINPUT(0, int(code_unit), flags, 0, None)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            raise OSError(
                f"SendInput failed ({ctypes.get_last_error()}) for unicode text"
            )

    def type_text(self, text: str, char_delay: float = 0.008) -> None:
        """Type Unicode text through SendInput without relying on the IME/clipboard."""
        raw = text.encode("utf-16-le")
        for index in range(0, len(raw), 2):
            code_unit = raw[index] | (raw[index + 1] << 8)
            self._unicode_key_event(code_unit, False)
            self._unicode_key_event(code_unit, True)
            if char_delay:
                time.sleep(char_delay)

    def ensure_stop_keys(self) -> bool:
        """F9 is our manual safety stop. Return True if it is held."""
        return bool(user32.GetAsyncKeyState(VK["f9"]) & 0x8000)

    # ------------------------------------------------------------------ mouse
    def click_client(self, x: int, y: int, settle: float = 0.1) -> None:
        """Left-click a point in game-client pixels (DPI-aware)."""
        self.focus(settle=0.0)
        self.update_rect()
        sx, sy = self.client[0] + int(x), self.client[1] + int(y)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.05)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(settle)

    def cursor_pos(self) -> tuple[int, int] | None:
        """Current physical desktop cursor position."""
        pt = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        return int(pt.x), int(pt.y)

    def move_cursor(self, x: float, y: float) -> None:
        """Move the physical desktop cursor (used by the lie-detector pilot)."""
        user32.SetCursorPos(int(round(x)), int(round(y)))

    def release_all_keys(self) -> None:
        """Best-effort key-up for every key this controller can hold."""
        for k in ("left", "right", "up", "down", "ctrl", "alt", "shift",
                  "x", "c", "z", "delete", "insert"):
            try:
                self._key_event(VK[k], True)
            except Exception:
                pass

    def click(self, x: int, y: int) -> None:
        self.focus()
        # Absolute coordinates in the 0..65535 normalized desktop space.
        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)
        inp = INPUT()
        inp.type = 0
        inp.mi = MOUSEINPUT(int(x * 65535 / max(1, sw - 1)), int(y * 65535 / max(1, sh - 1)), 0, 0x8001, 0, None)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        time.sleep(0.04)
        inp.mi.dwFlags = 0x8002
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # Release every key we might have left down.
        self.release_all_keys()
