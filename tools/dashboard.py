"""Night Orchard: the Maple Auto control-room panel.

Double-click ``StartBot.cmd`` to open this window.  The panel can inspect the
local administrator bridge, run preflight checks, start/stop the autopilot and
follow its live log.  ``--demo`` shows the same layout with synthetic data and
can never start or stop a real task.  ``--screenshot PATH`` is a developer
helper used to generate the preview image in docs/assets.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import panel_data as data  # noqa: E402
from bot.panel_state import PANEL_MUTEX_NAME  # noqa: E402
from bot import tuning  # noqa: E402
from bot import keybinds  # noqa: E402
from bot import chat_config  # noqa: E402

import tkinter as tk  # noqa: E402
from tkinter import font as tkfont  # noqa: E402
from tkinter import ttk  # noqa: E402

APP_TITLE = "Maple Auto · Control Room"
APP_ID = "guhz.MapleAuto.ControlRoom"
MUTEX_NAME = PANEL_MUTEX_NAME
ICON_PATH = ROOT / "assets" / "app.ico"
LOG_FILE = data.LOG_DIR / "dashboard.log"
BASE_W, BASE_H = 1240, 800
STOP_TIMEOUT_SECONDS = 8.0

# Night Orchard palette: ink-green ground, sap-lime actions, amber warnings.
BG = "#090E0B"
SURFACE = "#111813"
SURFACE_ALT = "#161F19"
SURFACE_HI = "#1B271F"
INSET = "#0B110D"
BORDER = "#26342A"
BORDER_SOFT = "#1B261F"
TEXT = "#EFF4E8"
MUTED = "#9AA89C"
DIM = "#606F65"
LIME = "#C7F36B"
LIME_HOVER = "#DCFF97"
MINT = "#7DE6CE"
AMBER = "#F5B65E"
RED = "#FF7B70"
RED_HOVER = "#301A17"
RED_DIM = "#653A34"
INK = "#091209"

SCALE = 1.0

data.user32.GetParent.argtypes = [wintypes.HWND]
data.user32.GetParent.restype = wintypes.HWND


def px(value: float) -> int:
    return int(round(value * SCALE))


def _write_log(message: str) -> None:
    try:
        data.LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")
    except OSError:
        pass


def _top_hwnd(widget: tk.Misc) -> int:
    hwnd = widget.winfo_id()
    try:
        parent = data.user32.GetParent(hwnd)
        return int(parent or hwnd)
    except Exception:
        return int(hwnd)


class HoverButton(tk.Frame):
    """Flat, tightly themed button with hover/disabled states."""

    STYLES = {
        "primary": {
            "bg": LIME, "hover": LIME_HOVER, "fg": INK, "border": LIME,
            "disabled_bg": SURFACE_ALT, "disabled_fg": DIM, "disabled_border": BORDER,
        },
        "secondary": {
            "bg": SURFACE_ALT, "hover": "#1E2B22", "fg": TEXT, "border": BORDER,
            "disabled_bg": SURFACE_ALT, "disabled_fg": DIM, "disabled_border": BORDER,
        },
        "danger": {
            "bg": SURFACE_ALT, "hover": RED_HOVER, "fg": RED, "border": RED_DIM,
            "disabled_bg": SURFACE_ALT, "disabled_fg": DIM, "disabled_border": BORDER,
        },
        "ghost": {
            "bg": SURFACE, "hover": SURFACE_HI, "fg": MUTED, "border": SURFACE,
            "disabled_bg": SURFACE_ALT, "disabled_fg": DIM, "disabled_border": BORDER,
        },
        "link": {
            "bg": BG, "hover": SURFACE_ALT, "fg": MUTED, "border": BG,
            "disabled_bg": BG, "disabled_fg": DIM, "disabled_border": BG,
        },
        "stepper": {
            "bg": INSET, "hover": SURFACE_HI, "fg": TEXT, "border": INSET,
            "disabled_bg": INSET, "disabled_fg": DIM, "disabled_border": INSET,
        },
    }

    def __init__(self, master, text, command, *, variant="secondary", font=None,
                 padx=14, pady=7):
        self._variant = variant
        self._command = command
        self._enabled = True
        self._hover = False
        style = self.STYLES[variant]
        if font is None:
            font = ("Microsoft YaHei UI", 9, "bold")
        super().__init__(master, bg=style["bg"], highlightbackground=style["border"],
                         highlightthickness=1, bd=0, cursor="hand2", takefocus=0)
        self.label = tk.Label(
            self, text=text, bg=style["bg"], fg=style["fg"], font=font,
            padx=px(padx), pady=px(pady), bd=0, cursor="hand2",
        )
        self.label.pack(fill="both", expand=True)
        for widget in (self, self.label):
            widget.bind("<Button-1>", self._on_click)
            widget.bind("<Enter>", self._on_enter)
            widget.bind("<Leave>", self._on_leave)

    def _colors(self):
        style = self.STYLES[self._variant]
        if not self._enabled:
            return style["disabled_bg"], style["disabled_fg"], style["disabled_border"]
        if self._hover:
            return style["hover"], style["fg"], style["border"]
        return style["bg"], style["fg"], style["border"]

    def _paint(self):
        bg, fg, border = self._colors()
        self.configure(bg=bg, highlightbackground=border)
        self.label.configure(bg=bg, fg=fg)

    def _on_click(self, _event=None):
        if self._enabled and self._command:
            self._command()

    def _on_enter(self, _event=None):
        if self._enabled:
            self._hover = True
            self._paint()

    def _on_leave(self, _event=None):
        if self._hover:
            self._hover = False
            self._paint()

    def set_enabled(self, enabled: bool):
        self._enabled = bool(enabled)
        self._hover = False
        self.configure(cursor="hand2" if enabled else "arrow")
        self.label.configure(cursor="hand2" if enabled else "arrow")
        self._paint()

    def set_text(self, text: str):
        self.label.configure(text=text)

    def set_variant(self, variant: str):
        self._variant = variant
        self._hover = False
        self._paint()


class NumberStepper(tk.Frame):
    """Compact themed numeric input with +/- step buttons and arrow keys."""

    def __init__(self, master, app, field: tuning.TuningField, value):
        super().__init__(master, bg=INSET, highlightbackground=BORDER,
                         highlightthickness=1, bd=0)
        self.app = app
        self.field = field
        self.var = tk.StringVar(master=app.root, value=field.format(value))
        self.minus = HoverButton(
            self, "−", lambda: self._nudge(-1), variant="stepper",
            font=app.fonts["small_bold"], padx=7, pady=3,
        )
        self.minus.pack(side="left")
        self.entry = tk.Entry(
            self, textvariable=self.var, width=6, justify="center",
            bg=INSET, fg=TEXT, insertbackground=TEXT, relief="flat", bd=0,
            highlightthickness=0, font=app.fonts["mono_bold"],
            selectbackground=LIME, selectforeground=INK,
        )
        self.entry.pack(side="left", padx=px(2), pady=px(3))
        self.plus = HoverButton(
            self, "+", lambda: self._nudge(1), variant="stepper",
            font=app.fonts["small_bold"], padx=7, pady=3,
        )
        self.plus.pack(side="left")
        self.entry.bind("<Up>", lambda _event: self._nudge(1))
        self.entry.bind("<Down>", lambda _event: self._nudge(-1))
        self.entry.bind("<FocusIn>", self._select_all)

    def _select_all(self, _event=None):
        self.entry.after_idle(self.entry.selection_range, 0, "end")

    def _nudge(self, direction: int):
        try:
            current = self.field.parse(self.var.get())
        except tuning.TuningError:
            current = self.field.default
        value = current + direction * self.field.step
        value = max(self.field.minimum, min(self.field.maximum, value))
        self.var.set(self.field.format(value))

    def get_value(self) -> str:
        return self.var.get().strip()

    def set_value(self, value):
        self.var.set(self.field.format(value))


class SparkLogo(tk.Canvas):
    """A small four-point sap-spark monogram drawn as vector geometry."""

    def __init__(self, master, size: int, bg: str):
        self._size = max(10, int(size))
        super().__init__(master, width=self._size, height=self._size, bg=bg,
                         highlightthickness=0, bd=0)
        self._bg = bg
        self.bind("<Configure>", self._draw)
        self._draw()

    def _draw(self, _event=None) -> None:
        self.delete("all")
        w = self.winfo_width()
        if w <= 1:
            w = self._size
        h = self.winfo_height()
        if h <= 1:
            h = self._size
        cx, cy = w / 2.0, h / 2.0
        r = min(w, h) * 0.47
        inner = r * 0.24
        points = [
            cx, cy - r,
            cx + inner, cy - inner,
            cx + r, cy,
            cx + inner, cy + inner,
            cx, cy + r,
            cx - inner, cy + inner,
            cx - r, cy,
            cx - inner, cy - inner,
        ]
        self.create_polygon(*points, fill=LIME, outline="")
        hole = max(1.5, r * 0.25)
        self.create_oval(cx - hole, cy - hole, cx + hole, cy + hole,
                         fill=self._bg, outline="")
        dot = max(1.0, r * 0.11)
        self.create_oval(cx - dot, cy - dot, cx + dot, cy + dot,
                         fill=AMBER, outline="")


class LinkPulse(tk.Canvas):
    """A small live-link oscilloscope.  The level reflects actual link state."""

    def __init__(self, master, bg: str):
        super().__init__(master, height=px(35), bg=bg, highlightthickness=0, bd=0)
        self._bg = bg
        self._level = 0.0
        self._color = BORDER
        self._phase = 0.0
        self.bind("<Configure>", self._draw)

    def set_state(self, level: float, color: str) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        self._color = color
        self._draw()

    def advance(self, seconds: float) -> None:
        if self._level > 0.01:
            self._phase += seconds * (2.6 + self._level * 2.0)
            self._draw()

    def _draw(self, _event=None) -> None:
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 8 or h <= 8:
            return
        # faint reference lines
        for fraction in (0.30, 0.70):
            y = h * fraction
            self.create_line(0, y, w, y, fill=BORDER_SOFT)
        mid = h / 2.0
        n = max(42, min(130, int(w / 5)))
        amplitude = (h * 0.38 * self._level) if self._level > 0.01 else h * 0.025
        points = []
        for i in range(n):
            t = i / (n - 1)
            x = w * t
            envelope = min(1.0, t * 7.0, (1.0 - t) * 7.0)
            wave = (
                math.sin(t * math.tau * 2.15 + self._phase * 1.7) * 0.55
                + math.sin(t * math.tau * 5.2 - self._phase * 1.15) * 0.24
                + math.sin(t * math.tau * 10.4 + self._phase * 0.55) * 0.10
            )
            points.extend((x, mid - wave * envelope * amplitude))
        if self._level > 0.01:
            self.create_line(*points, fill="#344322", width=max(2, px(3)),
                             smooth=True, splinesteps=5)
        self.create_line(*points, fill=self._color,
                         width=max(1, px(1.25)), smooth=True, splinesteps=5)
        if self._level > 0.01:
            radius = max(2, px(2.2))
            self.create_oval(w - radius * 3, points[-1] - radius,
                             w - radius, points[-1] + radius,
                             fill=self._color, outline="")


class HealthMeter(tk.Frame):
    def __init__(self, master, label: str, color: str, fonts: dict, bg: str):
        super().__init__(master, bg=bg)
        top = tk.Frame(self, bg=bg)
        top.pack(fill="x")
        tk.Label(top, text=label, bg=bg, fg=DIM, font=fonts["kicker"]).pack(side="left")
        self.value_label = tk.Label(top, text="--%", bg=bg, fg=TEXT,
                                    font=fonts["mono_bold"])
        self.value_label.pack(side="right")
        self.canvas = tk.Canvas(self, height=px(6), bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(fill="x", pady=(px(4), 0))
        self.canvas.bind("<Configure>", self._draw)
        self._color = color
        self._bg = bg
        self._value = None

    def set(self, value) -> None:
        if value is None:
            self._value = None
            self.value_label.configure(text="--%", fg=DIM)
        else:
            try:
                self._value = max(0.0, min(100.0, float(value)))
            except (TypeError, ValueError):
                self._value = None
            if self._value is None:
                self.value_label.configure(text="--%", fg=DIM)
            else:
                self.value_label.configure(text=f"{self._value:.0f}%", fg=TEXT)
        self._draw()

    def _draw(self, _event=None) -> None:
        canvas = self.canvas
        canvas.delete("all")
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 2 or h <= 2:
            return
        canvas.create_rectangle(0, 0, w, h, fill=SURFACE_HI, outline="")
        if self._value:
            fill = max(1, int(w * self._value / 100.0))
            canvas.create_rectangle(0, 0, fill, h, fill=self._color, outline="")


class ThemedDialog(tk.Toplevel):
    def __init__(self, app, title, message, *, details=None, buttons=None,
                 default=None, cancel=None, kicker="CONTROL ROOM / NOTICE",
                 accent=LIME, min_width=600):
        super().__init__(app.root)
        self.app = app
        self.result = None
        self.withdraw()
        self.title("Maple Auto")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(app.root)
        if ICON_PATH.is_file():
            try:
                self.iconbitmap(default=str(ICON_PATH))
            except tk.TclError:
                pass

        buttons = list(buttons or [("关闭", "close", "primary")])
        self._button_keys = [key for _, key, _ in buttons]
        self._default = default or self._button_keys[-1]
        self._cancel = cancel or ("cancel" if "cancel" in self._button_keys
                                  else self._button_keys[-1])

        self.update_idletasks()
        self.minsize(px(min_width), 0)
        outer = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER,
                         highlightthickness=1)
        outer.pack(fill="both", expand=True, padx=px(8), pady=px(8))
        body = tk.Frame(outer, bg=SURFACE)
        body.pack(fill="both", expand=True, padx=px(22), pady=px(18))

        top = tk.Frame(body, bg=SURFACE)
        top.pack(fill="x")
        tk.Frame(top, bg=accent, width=px(24), height=px(3)).pack(
            side="left", padx=(0, px(8)))
        tk.Label(top, text=kicker, bg=SURFACE, fg=DIM,
                 font=app.fonts["kicker"]).pack(side="left")

        tk.Label(body, text=title, bg=SURFACE, fg=TEXT, anchor="w",
                 justify="left", font=app.fonts["dialog_title"],
                 wraplength=px(580)).pack(fill="x", pady=(px(12), px(7)))
        tk.Label(body, text=message, bg=SURFACE, fg=MUTED, anchor="w",
                 justify="left", font=app.fonts["body"],
                 wraplength=px(580)).pack(fill="x")

        if details:
            text = details.rstrip()
            lines = max(4, min(17, text.count("\n") + 1))
            box = tk.Frame(body, bg=INSET, highlightbackground=BORDER,
                           highlightthickness=1)
            box.pack(fill="both", expand=True, pady=(px(14), 0))
            detail_widget = tk.Text(
                box, bg=INSET, fg="#B9C7B9", font=app.fonts["mono"],
                bd=0, relief="flat", wrap="word", padx=px(10), pady=px(8),
                height=lines, highlightthickness=0, insertwidth=0,
            )
            detail_widget.insert("1.0", text)
            detail_widget.configure(state="disabled")
            detail_widget.pack(fill="both", expand=True)

        button_row = tk.Frame(body, bg=SURFACE)
        button_row.pack(fill="x", pady=(px(16), 0))
        for label, key, kind in reversed(buttons):
            button = HoverButton(
                button_row, label, lambda k=key: self._choose(k), variant=kind,
                font=app.fonts["button"], padx=16, pady=8,
            )
            button.pack(side="right", padx=(px(8), 0))

        self.bind("<Return>", lambda _event: self._choose(self._default))
        self.bind("<Escape>", lambda _event: self._choose(self._cancel))
        self.protocol("WM_DELETE_WINDOW", lambda: self._choose(self._cancel))
        self.update_idletasks()
        self._center()
        self.deiconify()
        self.lift()
        self.focus_force()
        self.after(20, self._style)
        try:
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass

    def _style(self) -> None:
        if self.winfo_exists():
            try:
                data.darken_titlebar(
                    _top_hwnd(self), caption=BG, text=TEXT, border=BORDER
                )
            except Exception:
                pass

    def _center(self) -> None:
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()
        root = self.app.root
        x = root.winfo_rootx() + max(0, (root.winfo_width() - width) // 2)
        y = root.winfo_rooty() + max(0, (root.winfo_height() - height) // 2)
        self.geometry(f"+{x}+{y}")

    def _choose(self, key) -> None:
        if not self.winfo_exists():
            return
        self.result = key
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


class TuningDialog(tk.Toplevel):
    """Modal editor for potion thresholds and loop intervals."""

    def __init__(self, app, values=None, warning: str | None = None):
        super().__init__(app.root)
        self.app = app
        self.result = None
        self.values = tuning.validate_tuning(values or {})
        self.withdraw()
        self.title("Maple Auto")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(app.root)
        if ICON_PATH.is_file():
            try:
                self.iconbitmap(default=str(ICON_PATH))
            except tk.TclError:
                pass

        outer = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER,
                         highlightthickness=1)
        outer.pack(fill="both", expand=True, padx=px(8), pady=px(8))
        body = tk.Frame(outer, bg=SURFACE)
        body.pack(fill="both", expand=True, padx=px(22), pady=px(18))

        top = tk.Frame(body, bg=SURFACE)
        top.pack(fill="x")
        tk.Frame(top, bg=LIME, width=px(24), height=px(3)).pack(
            side="left", padx=(0, px(8)))
        tk.Label(top, text="CONTROL ROOM / TUNING", bg=SURFACE, fg=DIM,
                 font=app.fonts["kicker"]).pack(side="left")

        tk.Label(body, text="阈值与循环", bg=SURFACE, fg=TEXT, anchor="w",
                 justify="left", font=app.fonts["dialog_title"]).pack(
            fill="x", pady=(px(12), px(7)))
        tk.Label(
            body,
            text="红药/蓝药阈值按 HP/MP 百分比触发；循环时长按秒计算。"
                 "保存后，由本版面板启动的任务会实时读取；旧任务需要重启一次。",
            bg=SURFACE, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["body"], wraplength=px(730),
        ).pack(fill="x")

        cards = tk.Frame(body, bg=SURFACE)
        cards.pack(fill="both", expand=True, pady=(px(14), 0))
        cards.grid_columnconfigure(0, weight=1, uniform="tuning")
        cards.grid_columnconfigure(1, weight=1, uniform="tuning")
        self.fields = {}
        for column, (section_id, section_kicker, section_title) in enumerate(tuning.SECTIONS):
            card = tk.Frame(cards, bg=SURFACE_ALT, highlightbackground=BORDER,
                            highlightthickness=1)
            card.grid(
                row=0, column=column, sticky="nsew",
                padx=(0, px(10)) if column == 0 else (px(10), 0),
            )
            inner = tk.Frame(card, bg=SURFACE_ALT)
            inner.pack(fill="both", expand=True, padx=px(14), pady=px(12))
            tk.Label(inner, text=section_kicker, bg=SURFACE_ALT, fg=DIM,
                     font=app.fonts["micro"]).pack(anchor="w")
            tk.Label(inner, text=section_title, bg=SURFACE_ALT, fg=TEXT,
                     font=app.fonts["body_bold"]).pack(anchor="w", pady=(px(1), px(8)))
            for field in tuning.TUNING_FIELDS:
                if field.section == section_id:
                    self._build_field(inner, field)
            if section_id == tuning.SECTION_THRESHOLDS:
                tk.Label(
                    inner,
                    text=(
                        f"默认：红药 {tuning.DEFAULT_TUNING['hp_potion']}% / "
                        f"蓝药 {tuning.DEFAULT_TUNING['mp_potion']}%。\n"
                        "蓝药为 0 时只会在 MP 读数到 0 时触发。"
                    ),
                    bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
                    font=app.fonts["small"], wraplength=px(210),
                ).pack(fill="x", pady=(px(10), 0))
            elif section_id == tuning.SECTION_LOOPS:
                tk.Label(
                    inner,
                    text="Buff 的键位和各自周期已移至顶部“键位设置”管理。",
                    bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
                    font=app.fonts["small"], wraplength=px(240),
                ).pack(fill="x", pady=(px(10), 0))

        self.error_label = tk.Label(
            body, text=warning or "", bg=SURFACE, fg=RED, anchor="w",
            justify="left", font=app.fonts["small"], wraplength=px(730),
        )
        self.error_label.pack(fill="x", pady=(px(10), 0))

        button_row = tk.Frame(body, bg=SURFACE)
        button_row.pack(fill="x", pady=(px(8), 0))
        save = HoverButton(
            button_row, "保存并应用", self._save, variant="primary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        save.pack(side="right")
        cancel = HoverButton(
            button_row, "取消", lambda: self._close(None), variant="secondary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        cancel.pack(side="right", padx=(0, px(8)))
        reset = HoverButton(
            button_row, "恢复默认", self._reset_defaults, variant="secondary",
            font=app.fonts["button"], padx=14, pady=8,
        )
        reset.pack(side="left")

        self.bind("<Escape>", lambda _event: self._close(None))
        self.bind("<Return>", lambda _event: self._save())
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(None))
        self.update_idletasks()
        self.minsize(px(800), 0)
        self._center()
        self.deiconify()
        self.lift()
        self.focus_force()
        self.after(20, self._style)
        try:
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass
        if self.fields:
            first = self.fields.get(tuning.TUNING_FIELDS[0].key)
            if first is not None:
                self.after(60, first.entry.focus_set)

    def _build_field(self, parent, field: tuning.TuningField) -> None:
        row = tk.Frame(parent, bg=SURFACE_ALT)
        row.pack(fill="x", pady=px(6))
        row.grid_columnconfigure(0, weight=1)
        left = tk.Frame(row, bg=SURFACE_ALT)
        left.grid(row=0, column=0, sticky="w")
        tk.Label(left, text=field.label, bg=SURFACE_ALT, fg=TEXT,
                 font=self.app.fonts["small_bold"]).pack(anchor="w")
        tk.Label(left, text=field.hint, bg=SURFACE_ALT, fg=MUTED,
                 justify="left", font=self.app.fonts["small"],
                 wraplength=px(205)).pack(anchor="w", pady=(px(1), 0))
        right = tk.Frame(row, bg=SURFACE_ALT)
        right.grid(row=0, column=1, sticky="e")
        stepper = NumberStepper(right, self.app, field, self.values[field.key])
        stepper.pack(side="left")
        if field.unit:
            tk.Label(right, text=field.unit, bg=SURFACE_ALT, fg=MUTED,
                     font=self.app.fonts["small"]).pack(side="left", padx=(px(6), 0))
        self.fields[field.key] = stepper

    def _style(self) -> None:
        if self.winfo_exists():
            try:
                data.darken_titlebar(
                    _top_hwnd(self), caption=BG, text=TEXT, border=BORDER
                )
            except Exception:
                pass

    def _center(self) -> None:
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()
        root = self.app.root
        x = root.winfo_rootx() + max(0, (root.winfo_width() - width) // 2)
        y = root.winfo_rooty() + max(0, (root.winfo_height() - height) // 2)
        self.geometry(f"+{x}+{y}")

    def _show_error(self, message: str) -> None:
        self.error_label.configure(text=message)

    def _reset_defaults(self) -> None:
        for field in tuning.TUNING_FIELDS:
            self.fields[field.key].set_value(field.default)
        self.error_label.configure(text="")

    def _save(self) -> None:
        raw = {key: widget.get_value() for key, widget in self.fields.items()}
        try:
            values = tuning.validate_tuning(raw)
            tuning.write_tuning_file(tuning.TUNING_FILE, values)
        except tuning.TuningError as exc:
            self._show_error(str(exc))
            return
        except OSError as exc:
            self._show_error(f"无法写入 {tuning.TUNING_FILE.name}：{exc}")
            return
        self.result = values
        self._close(values)

    def _close(self, result) -> None:
        if not self.winfo_exists():
            return
        self.result = result
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


class KeybindDialog(tk.Toplevel):
    """Modal editor for combat/safety keys and per-buff repeat intervals."""

    def __init__(self, app, values=None, warning: str | None = None):
        super().__init__(app.root)
        self.app = app
        self.result = None
        try:
            self.values = keybinds.validate_keybinds(values or {})
        except keybinds.KeybindError as exc:
            self.values = keybinds.default_values()
            warning = warning or str(exc)
        self.withdraw()
        self.title("Maple Auto")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(app.root)
        if ICON_PATH.is_file():
            try:
                self.iconbitmap(default=str(ICON_PATH))
            except tk.TclError:
                pass

        self._style_combobox()
        outer = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER,
                         highlightthickness=1)
        outer.pack(fill="both", expand=True, padx=px(8), pady=px(8))
        body = tk.Frame(outer, bg=SURFACE)
        body.pack(fill="both", expand=True, padx=px(22), pady=px(18))

        top = tk.Frame(body, bg=SURFACE)
        top.pack(fill="x")
        tk.Frame(top, bg=LIME, width=px(24), height=px(3)).pack(
            side="left", padx=(0, px(8)))
        tk.Label(top, text="CONTROL ROOM / KEYBINDS", bg=SURFACE, fg=DIM,
                 font=app.fonts["kicker"]).pack(side="left")

        tk.Label(body, text="键位与 Buff", bg=SURFACE, fg=TEXT, anchor="w",
                 justify="left", font=app.fonts["dialog_title"]).pack(
            fill="x", pady=(px(12), px(7)))
        tk.Label(
            body,
            text="战斗策略只输出移动和普通/强力/群体攻击。喝药、坐下休息、拾取与 "
                 "Buff 由安全层独立处理；每个 Buff 按自己的键位和周期按键。"
                 "保存后，本版面板启动的任务会实时读取。",
            bg=SURFACE, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["body"], wraplength=px(840),
        ).pack(fill="x")
        tk.Label(
            body,
            text="可用键位：方向键、ctrl/alt/shift、space、insert/delete、"
                 "home/end/pgup/pgdn、f1-f8/f10-f12、a-z、0-9、=、-。",
            bg=SURFACE, fg=DIM, anchor="w", justify="left",
            font=app.fonts["small"], wraplength=px(840),
        ).pack(fill="x", pady=(px(3), 0))

        cards = tk.Frame(body, bg=SURFACE)
        cards.pack(fill="both", expand=True, pady=(px(12), 0))
        cards.grid_columnconfigure(0, weight=1, uniform="keybinds")
        cards.grid_columnconfigure(1, weight=1, uniform="keybinds")
        self.field_vars: dict[str, tk.StringVar] = {}
        for column, (section_id, section_kicker, section_title) in enumerate(
                keybinds.SECTIONS):
            card = tk.Frame(cards, bg=SURFACE_ALT, highlightbackground=BORDER,
                            highlightthickness=1)
            card.grid(
                row=0, column=column, sticky="nsew",
                padx=(0, px(8)) if column == 0 else (px(8), 0),
            )
            inner = tk.Frame(card, bg=SURFACE_ALT)
            inner.pack(fill="both", expand=True, padx=px(12), pady=px(10))
            tk.Label(inner, text=section_kicker, bg=SURFACE_ALT, fg=DIM,
                     font=app.fonts["micro"]).pack(anchor="w")
            tk.Label(inner, text=section_title, bg=SURFACE_ALT, fg=TEXT,
                     font=app.fonts["body_bold"]).pack(anchor="w", pady=(px(1), px(6)))
            for field in keybinds.KEYBIND_FIELDS:
                if field.section != section_id:
                    continue
                row = tk.Frame(inner, bg=SURFACE_ALT)
                row.pack(fill="x", pady=px(2))
                tk.Label(row, text=field.label, bg=SURFACE_ALT, fg=TEXT,
                         font=app.fonts["small"]).pack(side="left")
                var = tk.StringVar(master=self, value=self.values.key(field.key))
                self.field_vars[field.key] = var
                combo = ttk.Combobox(
                    row, textvariable=var, values=keybinds.KEY_OPTIONS,
                    state="readonly", width=9, style="Night.TCombobox",
                    font=app.fonts["mono"],
                )
                combo.pack(side="right")
            if section_id == keybinds.SECTION_SAFETY:
                tk.Label(
                    inner,
                    text="红药耗尽且 HP 偏低时，安全层会离开战斗去底层休息；"
                         "测谎弹窗期间同样暂停战斗。",
                    bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
                    font=app.fonts["small"], wraplength=px(380),
                ).pack(fill="x", pady=(px(8), 0))

        buff_card = tk.Frame(body, bg=SURFACE_ALT, highlightbackground=BORDER,
                             highlightthickness=1)
        buff_card.pack(fill="x", pady=(px(12), 0))
        buff_inner = tk.Frame(buff_card, bg=SURFACE_ALT)
        buff_inner.pack(fill="both", expand=True, padx=px(12), pady=px(10))
        buff_head = tk.Frame(buff_inner, bg=SURFACE_ALT)
        buff_head.pack(fill="x")
        tk.Label(buff_head, text="BUFF SCHEDULE", bg=SURFACE_ALT, fg=DIM,
                 font=app.fonts["micro"]).pack(side="left")
        add_button = HoverButton(
            buff_head, "添加 Buff", self._add_default_buff, variant="secondary",
            font=app.fonts["small_bold"], padx=10, pady=4,
        )
        add_button.pack(side="right")
        tk.Label(
            buff_inner,
            text="每个 Buff 独立计时；战斗模型不会选择这些键。",
            bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["small"],
        ).pack(fill="x", pady=(px(2), px(5)))
        header = tk.Frame(buff_inner, bg=SURFACE_ALT)
        header.pack(fill="x")
        for text, width in (("名称", 18), ("键位", 10), ("周期（秒）", 12), ("", 8)):
            tk.Label(header, text=text, bg=SURFACE_ALT, fg=DIM, width=width,
                     anchor="w", font=app.fonts["small"]).pack(side="left")
        self.buff_canvas = tk.Canvas(
            buff_inner, bg=SURFACE_ALT, highlightthickness=0, height=px(112),
        )
        self.buff_canvas.pack(side="left", fill="both", expand=True)
        scroll = tk.Scrollbar(
            buff_inner, orient="vertical", command=self.buff_canvas.yview,
            bg=SURFACE_ALT, troughcolor=INSET, highlightthickness=0,
        )
        scroll.pack(side="right", fill="y")
        self.buff_canvas.configure(yscrollcommand=scroll.set)
        self.buff_frame = tk.Frame(self.buff_canvas, bg=SURFACE_ALT)
        self._buff_window = self.buff_canvas.create_window(
            (0, 0), window=self.buff_frame, anchor="nw")
        self.buff_frame.bind(
            "<Configure>",
            lambda _event: self.buff_canvas.configure(
                scrollregion=self.buff_canvas.bbox("all")),
        )
        self.buff_canvas.bind(
            "<Configure>",
            lambda event: self.buff_canvas.itemconfigure(
                self._buff_window, width=event.width),
        )
        self.buff_canvas.bind("<MouseWheel>", self._scroll_buffs)
        self.buff_frame.bind("<MouseWheel>", self._scroll_buffs)
        self.buff_rows: list[dict] = []

        self.error_label = tk.Label(
            body, text=warning or "", bg=SURFACE, fg=RED, anchor="w",
            justify="left", font=app.fonts["small"], wraplength=px(840),
        )
        self.error_label.pack(fill="x", pady=(px(8), 0))

        button_row = tk.Frame(body, bg=SURFACE)
        button_row.pack(fill="x", pady=(px(6), 0))
        save = HoverButton(
            button_row, "保存并应用", self._save, variant="primary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        save.pack(side="right")
        cancel = HoverButton(
            button_row, "取消", lambda: self._close(None), variant="secondary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        cancel.pack(side="right", padx=(0, px(8)))
        reset = HoverButton(
            button_row, "恢复默认", self._reset_defaults, variant="secondary",
            font=app.fonts["button"], padx=14, pady=8,
        )
        reset.pack(side="left")

        self.bind("<Escape>", lambda _event: self._close(None))
        self.bind("<Return>", lambda _event: self._save())
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(None))
        for buff in self.values.buffs:
            self._append_buff(buff.name, buff.key, str(buff.interval))
        self.update_idletasks()
        self.minsize(px(880), 0)
        self._center()
        self.deiconify()
        self.lift()
        self.focus_force()
        self.after(20, self._style)
        try:
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass

    def _style_combobox(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Night.TCombobox", fieldbackground=INSET, background=SURFACE_ALT,
            foreground=TEXT, arrowcolor=TEXT, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, selectbackground=INSET,
            selectforeground=TEXT,
        )
        style.map(
            "Night.TCombobox",
            fieldbackground=[("readonly", INSET)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", INSET)],
            selectforeground=[("readonly", TEXT)],
        )

    def _style(self) -> None:
        if self.winfo_exists():
            try:
                data.darken_titlebar(
                    _top_hwnd(self), caption=BG, text=TEXT, border=BORDER
                )
            except Exception:
                pass

    def _center(self) -> None:
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()
        root = self.app.root
        x = root.winfo_rootx() + max(0, (root.winfo_width() - width) // 2)
        y = root.winfo_rooty() + max(0, (root.winfo_height() - height) // 2)
        self.geometry(f"+{x}+{y}")

    def _scroll_buffs(self, event) -> None:
        try:
            self.buff_canvas.yview_scroll(
                -1 if event.delta > 0 else 1, "units")
        except Exception:
            pass

    def _append_buff(self, name: str, key: str, interval: str) -> None:
        row = tk.Frame(self.buff_frame, bg=SURFACE_ALT)
        row.pack(fill="x", pady=px(2))
        name_var = tk.StringVar(master=self, value=name)
        key_var = tk.StringVar(master=self, value=key)
        interval_var = tk.StringVar(master=self, value=interval)
        name_entry = tk.Entry(
            row, textvariable=name_var, width=16, bg=INSET, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=0, highlightthickness=1,
            highlightbackground=BORDER, highlightcolor=LIME,
            font=self.app.fonts["mono"],
        )
        name_entry.pack(side="left", padx=(0, px(8)), ipady=px(3))
        combo = ttk.Combobox(
            row, textvariable=key_var, values=keybinds.KEY_OPTIONS,
            state="readonly", width=7, style="Night.TCombobox",
            font=self.app.fonts["mono"],
        )
        combo.pack(side="left", padx=(0, px(8)))
        interval_entry = tk.Entry(
            row, textvariable=interval_var, width=8, bg=INSET, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=0, highlightthickness=1,
            highlightbackground=BORDER, highlightcolor=LIME,
            font=self.app.fonts["mono"],
        )
        interval_entry.pack(side="left", padx=(0, px(8)), ipady=px(3))
        remove = HoverButton(
            row, "删除", lambda: self._remove_buff(row), variant="secondary",
            font=self.app.fonts["small"], padx=8, pady=3,
        )
        remove.pack(side="left")
        for child in (row, name_entry, combo, interval_entry):
            child.bind("<MouseWheel>", self._scroll_buffs)
        self.buff_rows.append({
            "frame": row, "name": name_var, "key": key_var,
            "interval": interval_var,
        })

    def _add_default_buff(self) -> None:
        if len(self.buff_rows) >= keybinds.MAX_BUFFS:
            self.error_label.configure(
                text=f"最多只能配置 {keybinds.MAX_BUFFS} 个 Buff")
            return
        used = {var.get() for var in self.field_vars.values()}
        used.update(row["key"].get() for row in self.buff_rows)
        preferred = list("1234567890") + list("abcdefghijklmnopqrstuvwxyz")
        choices = preferred + list(keybinds.KEY_OPTIONS)
        key = next((item for item in choices if item not in used), "")
        if not key:
            self.error_label.configure(text="没有可用的空闲键位")
            return
        self._append_buff(f"Buff {len(self.buff_rows) + 1}", key, "240")
        self.error_label.configure(text="")
        self.buff_frame.update_idletasks()
        self.buff_canvas.configure(scrollregion=self.buff_canvas.bbox("all"))
        self.buff_canvas.yview_moveto(1.0)

    def _remove_buff(self, frame) -> None:
        for index, row in enumerate(self.buff_rows):
            if row["frame"] is frame:
                frame.destroy()
                del self.buff_rows[index]
                break
        self.buff_frame.update_idletasks()
        self.buff_canvas.configure(scrollregion=self.buff_canvas.bbox("all"))

    def _reset_defaults(self) -> None:
        defaults = keybinds.default_values()
        for field in keybinds.KEYBIND_FIELDS:
            self.field_vars[field.key].set(defaults.key(field.key))
        for row in self.buff_rows:
            row["frame"].destroy()
        self.buff_rows = []
        for buff in defaults.buffs:
            self._append_buff(buff.name, buff.key, str(buff.interval))
        self.error_label.configure(text="")
        self.buff_frame.update_idletasks()
        self.buff_canvas.configure(scrollregion=self.buff_canvas.bbox("all"))

    def _save(self) -> None:
        raw = {
            "keys": {key: var.get() for key, var in self.field_vars.items()},
            "buffs": [
                {"name": row["name"].get(), "key": row["key"].get(),
                 "interval": row["interval"].get()}
                for row in self.buff_rows
            ],
        }
        try:
            values = keybinds.validate_keybinds(raw)
            keybinds.write_keybinds_file(keybinds.KEYBINDS_FILE, values)
        except keybinds.KeybindError as exc:
            self.error_label.configure(text=str(exc))
            return
        except OSError as exc:
            self.error_label.configure(
                text=f"无法写入 {keybinds.KEYBINDS_FILE.name}：{exc}")
            return
        self.result = values
        self._close(values)

    def _close(self, result) -> None:
        if not self.winfo_exists():
            return
        self.result = result
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


class ChatSettingsDialog(tk.Toplevel):
    """Modal editor for the local DeepSeek key and chat/party switches."""

    def __init__(self, app, values=None, warning: str | None = None):
        super().__init__(app.root)
        self.app = app
        self.result = None
        self.values = chat_config.validate_chat_settings(values or {})
        self.auto_reply = bool(self.values["auto_reply"])
        self.accept_party = bool(self.values["accept_party"])
        self._show_key = False
        self.withdraw()
        self.title("Maple Auto")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(app.root)
        if ICON_PATH.is_file():
            try:
                self.iconbitmap(default=str(ICON_PATH))
            except tk.TclError:
                pass

        outer = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER,
                         highlightthickness=1)
        outer.pack(fill="both", expand=True, padx=px(8), pady=px(8))
        body = tk.Frame(outer, bg=SURFACE)
        body.pack(fill="both", expand=True, padx=px(22), pady=px(18))

        top = tk.Frame(body, bg=SURFACE)
        top.pack(fill="x")
        tk.Frame(top, bg=LIME, width=px(24), height=px(3)).pack(
            side="left", padx=(0, px(8)))
        tk.Label(top, text="CONTROL ROOM / CHAT + PARTY", bg=SURFACE, fg=DIM,
                 font=app.fonts["kicker"]).pack(side="left")

        tk.Label(body, text="聊天与组队", bg=SURFACE, fg=TEXT, anchor="w",
                 justify="left", font=app.fonts["dialog_title"]).pack(
            fill="x", pady=(px(12), px(7)))
        tk.Label(
            body,
            text="自动回复同地图玩家的普通聊天，并自动接受组队邀请。"
                 "聊天内容会发送给 DeepSeek 生成一句很短的中文回复。",
            bg=SURFACE, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["body"], wraplength=px(690),
        ).pack(fill="x")

        card = tk.Frame(body, bg=SURFACE_ALT, highlightbackground=BORDER,
                        highlightthickness=1)
        card.pack(fill="both", expand=True, pady=(px(14), 0))
        inner = tk.Frame(card, bg=SURFACE_ALT)
        inner.pack(fill="both", expand=True, padx=px(14), pady=px(12))

        tk.Label(inner, text="DEEPSEEK API", bg=SURFACE_ALT, fg=DIM,
                 font=app.fonts["micro"]).pack(anchor="w")
        tk.Label(inner, text="API 密钥", bg=SURFACE_ALT, fg=TEXT,
                 font=app.fonts["body_bold"]).pack(anchor="w", pady=(px(2), px(2)))
        tk.Label(
            inner,
            text="仅保存在本机 bot\\chat_settings.json，不写入日志、不进 Git/发布包；"
                 "运行中的新版任务会读取保存后的设置。",
            bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["small"], wraplength=px(640),
        ).pack(anchor="w", pady=(0, px(6)))

        key_row = tk.Frame(inner, bg=SURFACE_ALT)
        key_row.pack(fill="x")
        self.key_var = tk.StringVar(master=app.root, value=self.values["api_key"])
        key_box = tk.Frame(key_row, bg=INSET, highlightbackground=BORDER,
                           highlightthickness=1)
        key_box.pack(side="left", fill="x", expand=True)
        self.key_entry = tk.Entry(
            key_box, textvariable=self.key_var, show="•", width=48,
            bg=INSET, fg=TEXT, insertbackground=TEXT, relief="flat", bd=0,
            highlightthickness=0, font=app.fonts["mono"],
            selectbackground=LIME, selectforeground=INK,
        )
        self.key_entry.pack(side="left", fill="x", expand=True, padx=px(8), pady=px(6))
        self.show_key_button = HoverButton(
            key_row, "显示", self._toggle_key_visibility, variant="secondary",
            font=app.fonts["small_bold"], padx=10, pady=5,
        )
        self.show_key_button.pack(side="left", padx=(px(8), 0))
        self.key_entry.bind("<FocusIn>", lambda _event: self.key_entry.after_idle(
            self.key_entry.selection_range, 0, "end"))

        divider = tk.Frame(inner, bg=BORDER, height=1)
        divider.pack(fill="x", pady=px(12))
        tk.Label(inner, text="AUTOMATION", bg=SURFACE_ALT, fg=DIM,
                 font=app.fonts["micro"]).pack(anchor="w")

        self.reply_button = self._build_toggle(
            inner, "自动回复附近聊天",
            "只读取底部普通同图聊天（灰色背景、粉色文字）；忽略喇叭、系统消息和自己的消息。",
            self.auto_reply, self._toggle_auto_reply,
        )
        self.party_button = self._build_toggle(
            inner, "自动接受组队邀请",
            "使用 Windows 中文 OCR 检测带“邀请/组队”的确认窗口，并点击“确定”。",
            self.accept_party, self._toggle_accept_party,
        )

        tk.Label(
            inner,
            text="回复上限固定为 100 个字符，提示词要求通常只回几个字；"
                 "每条新消息最多调用一次 API，并有冷却，以节省 token。"
                 "API 费用由你的 DeepSeek 账号承担。",
            bg=SURFACE_ALT, fg=MUTED, anchor="w", justify="left",
            font=app.fonts["small"], wraplength=px(640),
        ).pack(fill="x", pady=(px(8), 0))

        self.error_label = tk.Label(
            body, text=warning or "", bg=SURFACE, fg=RED, anchor="w",
            justify="left", font=app.fonts["small"], wraplength=px(690),
        )
        self.error_label.pack(fill="x", pady=(px(8), 0))

        button_row = tk.Frame(body, bg=SURFACE)
        button_row.pack(fill="x", pady=(px(6), 0))
        save = HoverButton(
            button_row, "保存并应用", self._save, variant="primary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        save.pack(side="right")
        cancel = HoverButton(
            button_row, "取消", lambda: self._close(None), variant="secondary",
            font=app.fonts["button"], padx=16, pady=8,
        )
        cancel.pack(side="right", padx=(0, px(8)))

        self.bind("<Escape>", lambda _event: self._close(None))
        self.bind("<Return>", lambda _event: self._save())
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(None))
        self.update_idletasks()
        self.minsize(px(760), 0)
        self._center()
        self.deiconify()
        self.lift()
        self.focus_force()
        self.after(20, self._style)
        try:
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass
        self.after(60, self.key_entry.focus_set)

    def _build_toggle(self, parent, label: str, hint: str, value: bool, command):
        row = tk.Frame(parent, bg=SURFACE_ALT)
        row.pack(fill="x", pady=px(7))
        row.grid_columnconfigure(0, weight=1)
        left = tk.Frame(row, bg=SURFACE_ALT)
        left.grid(row=0, column=0, sticky="w")
        tk.Label(left, text=label, bg=SURFACE_ALT, fg=TEXT,
                 font=self.app.fonts["body_bold"]).pack(anchor="w")
        tk.Label(left, text=hint, bg=SURFACE_ALT, fg=MUTED, justify="left",
                 font=self.app.fonts["small"], wraplength=px(470)).pack(
            anchor="w", pady=(px(1), 0))
        button = HoverButton(
            row, "已开启" if value else "已关闭", command, variant="secondary",
            font=self.app.fonts["small_bold"], padx=12, pady=6,
        )
        button.grid(row=0, column=1, sticky="e", padx=(px(12), 0))
        button.set_variant("primary" if value else "secondary")
        return button

    def _paint_toggle(self, button, value: bool) -> None:
        button.set_variant("primary" if value else "secondary")
        button.set_text("已开启" if value else "已关闭")

    def _toggle_auto_reply(self) -> None:
        self.auto_reply = not self.auto_reply
        self._paint_toggle(self.reply_button, self.auto_reply)

    def _toggle_accept_party(self) -> None:
        self.accept_party = not self.accept_party
        self._paint_toggle(self.party_button, self.accept_party)

    def _toggle_key_visibility(self) -> None:
        self._show_key = not self._show_key
        self.key_entry.configure(show="" if self._show_key else "•")
        self.show_key_button.set_text("隐藏" if self._show_key else "显示")

    def _style(self) -> None:
        if self.winfo_exists():
            try:
                data.darken_titlebar(
                    _top_hwnd(self), caption=BG, text=TEXT, border=BORDER
                )
            except Exception:
                pass

    def _center(self) -> None:
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()
        root = self.app.root
        x = root.winfo_rootx() + max(0, (root.winfo_width() - width) // 2)
        y = root.winfo_rooty() + max(0, (root.winfo_height() - height) // 2)
        self.geometry(f"+{x}+{y}")

    def _show_error(self, message: str) -> None:
        self.error_label.configure(text=message)

    def _save(self) -> None:
        raw = {
            "api_key": self.key_var.get(),
            "auto_reply": bool(self.auto_reply),
            "accept_party": bool(self.accept_party),
        }
        try:
            values = chat_config.validate_chat_settings(raw)
            if values["auto_reply"] and not values["api_key"]:
                raise chat_config.ChatSettingsError(
                    "启用自动回复需要填写 DeepSeek API 密钥；"
                    "如果只想自动接受组队邀请，请关闭自动回复。"
                )
            chat_config.write_chat_settings(chat_config.CHAT_SETTINGS_FILE, values)
        except chat_config.ChatSettingsError as exc:
            self._show_error(str(exc))
            return
        except OSError as exc:
            self._show_error(f"无法写入 {chat_config.CHAT_SETTINGS_FILE.name}：{exc}")
            return
        self.result = values
        self._close(values)

    def _close(self, result) -> None:
        if not self.winfo_exists():
            return
        self.result = result
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


class ControlRoom:
    def __init__(self, demo: bool = False, screenshot: str | None = None):
        self.demo = bool(demo)
        self.screenshot = screenshot
        self._demo_base = time.time()
        self._closing = False
        self._poll_after = None
        self._busy = None
        self._busy_message = ""
        self._stopping = False
        self._stop_started_at = None
        self._snapshot = None
        self._jobs = []
        self._jobs_sorted = []
        self._active_job = None
        self._selected_job = None
        self._active_job_id = None
        self._selected_job_id = None
        self._jobs_sig = None
        self._log_sig = None
        self._events = queue.Queue()
        self._pulse_level = 0.0
        self._pulse_color = BORDER

        self.root = tk.Tk(className="MapleAutoControlRoom")
        self.root.withdraw()
        self.root.title(APP_TITLE)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if ICON_PATH.is_file():
            try:
                self.root.iconbitmap(str(ICON_PATH))
                self.root.iconbitmap(default=str(ICON_PATH))
            except tk.TclError:
                pass
        self.root.report_callback_exception = self._report_callback_exception

        self._load_fonts()
        self._build()
        self._place_window()
        self.root.update_idletasks()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.root.after(40, self._dark_chrome)
        self.root.after(60, self._poll)
        self.root.after(90, self._drain_events)
        self.root.after(120, self._animate)
        self.root.after(250, self._clock_tick)
        if self.screenshot:
            self.root.after(1500, self._auto_screenshot)

    # ------------------------------------------------------------------ theme
    def _load_fonts(self) -> None:
        families = set(tkfont.families(self.root))

        def pick(*names: str) -> str:
            for name in names:
                if name in families:
                    return name
            return names[-1]

        brand = pick("Bahnschrift", "Segoe UI Variable Display", "Segoe UI", "Arial")
        cjk = pick("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Arial")
        mono = pick("Cascadia Mono", "Consolas", "Courier New")

        def font(family: str, size: int, weight: str = "normal") -> tkfont.Font:
            return tkfont.Font(root=self.root, family=family, size=size, weight=weight)

        self.fonts = {
            "brand": font(brand, 14, "bold"),
            "kicker": font(brand, 8, "bold"),
            "micro": font(brand, 7),
            "display": font(cjk, 34, "bold"),
            "card_title": font(cjk, 13, "bold"),
            "body": font(cjk, 9),
            "body_bold": font(cjk, 9, "bold"),
            "small": font(cjk, 8),
            "small_bold": font(cjk, 8, "bold"),
            "mono": font(mono, 8),
            "mono_bold": font(mono, 8, "bold"),
            "log": font(mono, 8),
            "clock": font(mono, 13, "bold"),
            "dialog_title": font(cjk, 15, "bold"),
            "button": font(cjk, 9, "bold"),
            "link": font(cjk, 8),
        }

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill="both", expand=True, padx=px(24), pady=px(16))
        self._build_header(outer)
        self._build_hero(outer)
        self._build_main(outer)
        self._build_footer(outer)

    def _build_header(self, outer) -> None:
        header = tk.Frame(outer, bg=BG, height=px(44))
        header.pack(fill="x")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left")
        SparkLogo(brand, px(30), BG).pack(side="left", padx=(0, px(10)))

        text = tk.Frame(brand, bg=BG)
        text.pack(side="left")
        brand_line = tk.Frame(text, bg=BG)
        brand_line.pack(anchor="w")
        tk.Label(brand_line, text="MAPLE", bg=BG, fg=TEXT,
                 font=self.fonts["brand"]).pack(side="left")
        tk.Label(brand_line, text=" / ", bg=BG, fg=AMBER,
                 font=self.fonts["brand"]).pack(side="left")
        tk.Label(brand_line, text="AUTO", bg=BG, fg=TEXT,
                 font=self.fonts["brand"]).pack(side="left")
        tk.Label(text, text="NIGHT ORCHARD  ·  CONTROL ROOM", bg=BG, fg=DIM,
                 font=self.fonts["micro"]).pack(anchor="w")

        clock_box = tk.Frame(header, bg=BG)
        clock_box.pack(side="right")
        self.clock_label = tk.Label(clock_box, text="--:--:--", bg=BG, fg=TEXT,
                                    font=self.fonts["clock"], anchor="e")
        self.clock_label.pack(anchor="e")
        self.date_label = tk.Label(clock_box, text="", bg=BG, fg=DIM,
                                   font=self.fonts["micro"], anchor="e")
        self.date_label.pack(anchor="e")
        self.return_button = HoverButton(
            header, "返回游戏", self._on_return_game, variant="secondary",
            font=self.fonts["small_bold"], padx=12, pady=6,
        )
        self.return_button.pack(side="right", padx=(0, px(18)))
        self.tuning_button = HoverButton(
            header, "阈值设置", self._on_tuning, variant="secondary",
            font=self.fonts["small_bold"], padx=12, pady=6,
        )
        self.tuning_button.pack(side="right", padx=(0, px(8)))
        self.chat_button = HoverButton(
            header, "聊天设置", self._on_chat_settings, variant="secondary",
            font=self.fonts["small_bold"], padx=12, pady=6,
        )
        self.chat_button.pack(side="right", padx=(0, px(8)))
        self.keybind_button = HoverButton(
            header, "键位设置", self._on_keybinds, variant="secondary",
            font=self.fonts["small_bold"], padx=12, pady=6,
        )
        self.keybind_button.pack(side="right", padx=(0, px(8)))

    def _build_hero(self, outer) -> None:
        hero = tk.Frame(outer, bg=SURFACE, highlightbackground=BORDER,
                        highlightthickness=1, height=px(196))
        hero.pack(fill="x", pady=(px(10), px(14)))
        hero.pack_propagate(False)
        hero.grid_rowconfigure(0, weight=1)
        hero.grid_columnconfigure(0, weight=7, uniform="hero")
        hero.grid_columnconfigure(2, weight=5, uniform="hero")
        sep = tk.Frame(hero, bg=BORDER, width=1)
        sep.grid(row=0, column=1, sticky="ns")

        left = tk.Frame(hero, bg=SURFACE)
        left.grid(row=0, column=0, sticky="nsew")
        left_inner = tk.Frame(left, bg=SURFACE)
        left_inner.pack(fill="both", expand=True, padx=px(18), pady=px(14))

        kicker_row = tk.Frame(left_inner, bg=SURFACE)
        kicker_row.pack(fill="x")
        self.hero_dot = tk.Label(kicker_row, text="●", bg=SURFACE, fg=DIM,
                                 font=self.fonts["kicker"])
        self.hero_dot.pack(side="left", padx=(0, px(6)))
        tk.Label(kicker_row, text="AUTOPILOT STATUS", bg=SURFACE, fg=MUTED,
                 font=self.fonts["kicker"]).pack(side="left")
        self.hero_chip = tk.Label(kicker_row, text="IDLE", bg=SURFACE, fg=DIM,
                                  font=self.fonts["kicker"])
        self.hero_chip.pack(side="right")

        self.hero_status = tk.Label(left_inner, text="待机中", bg=SURFACE, fg=TEXT,
                                    font=self.fonts["display"], anchor="w")
        self.hero_status.pack(anchor="w", pady=(px(3), 0))
        self.hero_sub = tk.Label(
            left_inner, text="正在读取控制台数据…", bg=SURFACE, fg=MUTED,
            font=self.fonts["body"], anchor="w", justify="left",
            wraplength=px(620),
        )
        self.hero_sub.pack(anchor="w", pady=(px(2), px(12)))

        controls = tk.Frame(left_inner, bg=SURFACE)
        controls.pack(fill="x")
        self.start_button = HoverButton(
            controls, "启动挂机", self._on_start, variant="primary",
            font=self.fonts["button"], padx=18, pady=9,
        )
        self.start_button.pack(side="left")
        self.stop_button = HoverButton(
            controls, "停止挂机", self._on_stop, variant="danger",
            font=self.fonts["button"], padx=15, pady=9,
        )
        self.stop_button.pack(side="left", padx=(px(8), 0))
        self.force_button = HoverButton(
            controls, "强制结束", self._on_force, variant="ghost",
            font=self.fonts["small_bold"], padx=11, pady=9,
        )
        self.force_button.pack(side="left", padx=(px(8), 0))
        tk.Label(controls, text="F9 = 安全停止", bg=SURFACE, fg=DIM,
                 font=self.fonts["small"]).pack(side="right")

        right = tk.Frame(hero, bg=SURFACE_ALT)
        right.grid(row=0, column=2, sticky="nsew")
        right_inner = tk.Frame(right, bg=SURFACE_ALT)
        right_inner.pack(fill="both", expand=True, padx=px(14), pady=px(12))
        link_head = tk.Frame(right_inner, bg=SURFACE_ALT)
        link_head.pack(fill="x")
        tk.Label(link_head, text="LIVE LINK", bg=SURFACE_ALT, fg=MUTED,
                 font=self.fonts["kicker"]).pack(side="left")
        self.link_badge = tk.Label(link_head, text="STANDBY", bg=SURFACE_ALT,
                                   fg=DIM, font=self.fonts["micro"])
        self.link_badge.pack(side="right")
        self.link_pulse = LinkPulse(right_inner, SURFACE_ALT)
        self.link_pulse.pack(fill="x", pady=(px(2), px(4)))

        self.link_widgets = {}
        for key, label in (
            ("bridge", "ADMIN BRIDGE"),
            ("game", "GAME CLIENT"),
            ("solver", "LIE SOLVER"),
            ("nameplate", "NAMEPLATE"),
        ):
            row = tk.Frame(right_inner, bg=SURFACE_ALT)
            row.pack(fill="x", pady=px(0.5))
            dot = tk.Label(row, text="●", bg=SURFACE_ALT, fg=DIM,
                           font=self.fonts["kicker"])
            dot.pack(side="left", padx=(0, px(6)))
            tk.Label(row, text=label, bg=SURFACE_ALT, fg=MUTED,
                     font=self.fonts["kicker"]).pack(side="left")
            value = tk.Label(row, text="—", bg=SURFACE_ALT, fg=MUTED,
                             font=self.fonts["small"], anchor="e")
            value.pack(side="right")
            self.link_widgets[key] = (dot, value)

    def _build_main(self, outer) -> None:
        main = tk.Frame(outer, bg=BG)
        main.pack(fill="both", expand=True)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=4, uniform="bottom")
        main.grid_columnconfigure(1, weight=9, uniform="bottom")

        left = tk.Frame(main, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, px(14)))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        telemetry_card, telemetry_body = self._make_card(left, fixed_height=158)
        telemetry_card.grid(row=0, column=0, sticky="ew")
        self._build_telemetry(telemetry_body)

        tasks_card, tasks_body = self._make_card(left)
        tasks_card.grid(row=1, column=0, sticky="nsew", pady=(px(10), 0))
        self._build_tasks(tasks_body)

        right = tk.Frame(main, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        log_card, log_body = self._make_card(right)
        log_card.pack(fill="both", expand=True)
        self._build_log(log_body)

    def _make_card(self, parent, fixed_height=None):
        card = tk.Frame(parent, bg=SURFACE, highlightbackground=BORDER,
                        highlightthickness=1, bd=0)
        if fixed_height is not None:
            card.configure(height=px(fixed_height))
            card.grid_propagate(False)
            card.pack_propagate(False)
        body = tk.Frame(card, bg=SURFACE)
        body.pack(fill="both", expand=True, padx=px(14), pady=px(10))
        return card, body

    def _card_header(self, body, kicker: str, title: str, meta: str = ""):
        header = tk.Frame(body, bg=SURFACE)
        header.pack(fill="x", pady=(0, px(7)))
        top = tk.Frame(header, bg=SURFACE)
        top.pack(fill="x")
        tk.Label(top, text=kicker, bg=SURFACE, fg=DIM,
                 font=self.fonts["kicker"]).pack(side="left")
        meta_label = tk.Label(top, text=meta, bg=SURFACE, fg=DIM,
                              font=self.fonts["mono"], anchor="e")
        meta_label.pack(side="right")
        tk.Label(header, text=title, bg=SURFACE, fg=TEXT,
                 font=self.fonts["card_title"], anchor="w").pack(
                     fill="x", pady=(px(2), 0))
        return meta_label

    def _build_telemetry(self, body) -> None:
        self.telemetry_meta = self._card_header(body, "01 / TELEMETRY", "实时遥测")
        meters = tk.Frame(body, bg=SURFACE)
        meters.pack(fill="x", pady=(px(2), px(8)))
        meters.grid_columnconfigure(0, weight=1, uniform="meters")
        meters.grid_columnconfigure(1, weight=1, uniform="meters")
        self.hp_meter = HealthMeter(meters, "HP", LIME, self.fonts, SURFACE)
        self.hp_meter.grid(row=0, column=0, sticky="ew", padx=(0, px(14)))
        self.mp_meter = HealthMeter(meters, "MP", MINT, self.fonts, SURFACE)
        self.mp_meter.grid(row=0, column=1, sticky="ew")

        stats = tk.Frame(body, bg=SURFACE)
        stats.pack(fill="x", pady=(0, 0))
        for col in range(3):
            stats.grid_columnconfigure(col, weight=1)
        self.stat_labels = {}
        for col, (key, caption) in enumerate((
            ("floor", "FLOOR"), ("targets", "TARGETS"), ("action", "ACTION")
        )):
            cell = tk.Frame(stats, bg=SURFACE)
            cell.grid(row=0, column=col, sticky="w")
            tk.Label(cell, text=caption, bg=SURFACE, fg=DIM,
                     font=self.fonts["micro"]).pack(anchor="w")
            value = tk.Label(cell, text="—", bg=SURFACE, fg=TEXT,
                             font=self.fonts["small_bold"])
            value.pack(anchor="w")
            self.stat_labels[key] = value

    def _build_tasks(self, body) -> None:
        self.tasks_meta = self._card_header(body, "02 / QUEUE", "挂机任务")
        hint = tk.Label(body, text="点击任务行切换下方日志", bg=SURFACE, fg=DIM,
                        font=self.fonts["small"])
        hint.pack(side="bottom", anchor="w", pady=(px(6), 0))
        self.jobs_box = tk.Frame(body, bg=SURFACE)
        self.jobs_box.pack(fill="both", expand=True)

    def _build_log(self, body) -> None:
        self.log_meta = self._card_header(body, "03 / STREAM", "运行日志",
                                           "无任务")
        box = tk.Frame(body, bg=INSET, highlightbackground=BORDER,
                       highlightthickness=1)
        box.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            box, bg=INSET, fg="#C6D2C7", font=self.fonts["log"],
            bd=0, relief="flat", wrap="word", state="disabled",
            padx=px(9), pady=px(7), highlightthickness=0, insertwidth=0,
            selectbackground=LIME, selectforeground=INK, cursor="arrow",
            spacing1=px(1), spacing3=px(1),
        )
        self.log_text.pack(fill="both", expand=True)
        for name, color in (
            ("time", DIM), ("normal", "#C6D2C7"), ("dim", DIM),
            ("ok", LIME), ("warn", AMBER), ("error", RED),
        ):
            self.log_text.tag_configure(name, foreground=color)

    def _build_footer(self, outer) -> None:
        footer = tk.Frame(outer, bg=BG)
        footer.pack(fill="x", pady=(px(8), 0))
        self.footer_env = HoverButton(
            footer, "环境自检", self._on_env_check, variant="link",
            font=self.fonts["link"], padx=6, pady=2,
        )
        self.footer_capture = HoverButton(
            footer, "截取名牌", self._on_capture, variant="link",
            font=self.fonts["link"], padx=6, pady=2,
        )
        self.footer_logs = HoverButton(
            footer, "日志文件夹", self._on_logs, variant="link",
            font=self.fonts["link"], padx=6, pady=2,
        )
        self.footer_docs = HoverButton(
            footer, "应用边界", self._on_docs, variant="link",
            font=self.fonts["link"], padx=6, pady=2,
        )
        for button in (self.footer_env, self.footer_capture,
                       self.footer_logs, self.footer_docs):
            button.pack(side="left")
        tk.Label(footer, text="v0.1.0", bg=BG, fg=DIM,
                 font=self.fonts["mono"]).pack(side="right")
        self.footer_note = tk.Label(
            footer,
            text="关闭面板不停止任务  ·  游戏失焦时输入暂停  ·  非官方研究工具",
            bg=BG, fg=DIM, font=self.fonts["small"],
        )
        self.footer_note.pack(side="right", padx=(0, px(16)))

    # -------------------------------------------------------------- lifecycle
    def _place_window(self) -> None:
        width, height = px(BASE_W), px(BASE_H)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width = min(width, max(px(960), screen_w - px(48)))
        height = min(height, max(px(620), screen_h - px(96)))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.resizable(False, False)

    def _dark_chrome(self) -> None:
        if self._closing:
            return
        try:
            data.darken_titlebar(
                _top_hwnd(self.root), caption=BG, text=TEXT, border=BORDER
            )
        except Exception:
            pass

    def _close_now(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._poll_after is not None:
            try:
                self.root.after_cancel(self._poll_after)
            except Exception:
                pass
            self._poll_after = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _on_close(self) -> None:
        if self._closing:
            return
        if self._busy:
            self._dialog(
                "操作正在进行",
                "面板正在执行自检、截取或启动操作。请等待它结束后再关闭。",
                kicker="CONTROL ROOM / BUSY", accent=AMBER,
            )
            return
        if self.demo:
            self._close_now()
            return
        active = self._active_job is not None
        if active:
            game = (self._snapshot or {}).get("game")
            buttons = []
            if game:
                buttons = [
                    ("返回面板", "cancel", "secondary"),
                    ("仅关闭", "close", "secondary"),
                    ("返回游戏并关闭", "focus_close", "primary"),
                ]
            else:
                buttons = [
                    ("返回面板", "cancel", "secondary"),
                    ("仅关闭", "close", "primary"),
                ]
            if game:
                message = (
                    "挂机任务会在后台继续运行。关闭面板不会停止它，但游戏窗口不在"
                    "前台时输入会暂停。可以关闭前切回游戏。"
                )
            else:
                message = (
                    "挂机任务会在后台继续运行。关闭面板不会停止它。当前没有检测到"
                    "游戏窗口；需要时可重新打开控制面板检查。"
                )
            choice = self._dialog(
                "后台任务仍在运行", message, buttons=buttons, default="cancel",
                kicker="CONTROL ROOM / TASK ACTIVE", accent=AMBER,
            )
            if choice == "focus_close":
                data.focus_game_window()
                self._close_now()
            elif choice == "close":
                self._close_now()
            return
        self._close_now()

    # ------------------------------------------------------------------ dialogs
    def _dialog(self, title, message, *, details=None, buttons=None,
                default=None, cancel=None, kicker="CONTROL ROOM / NOTICE",
                accent=LIME, min_width=600):
        dialog = ThemedDialog(
            self, title, message, details=details, buttons=buttons, default=default,
            cancel=cancel, kicker=kicker, accent=accent, min_width=min_width,
        )
        self.root.wait_window(dialog)
        return dialog.result

    def _demo_notice(self) -> None:
        self._dialog(
            "演示模式", "当前是控制面板的视觉预览，使用演示数据；不会启动、停止或"
            "修改任何真实任务。",
            kicker="CONTROL ROOM / PREVIEW", accent=AMBER,
        )

    # ------------------------------------------------------------------- data
    def _collect_snapshot(self) -> dict:
        if self.demo:
            return data.demo_snapshot(self._demo_base)
        bridge = data.bridge_snapshot(timeout=0.9)
        jobs = bridge.get("jobs", []) if bridge.get("online") else []
        return {
            "bridge": bridge,
            "jobs": jobs,
            "game": data.detect_game_window(),
            "live": data.read_live_status(),
            "assets": {
                "nameplate": (ROOT / "bot" / "nameplate.png").is_file(),
                "templates": all((ROOT / "bot" / name).is_file() for name in (
                    "lie_detector.png", "lie_success_dialog.png")),
            },
            "solver": data.solver_status(),
        }

    def _poll(self) -> None:
        self._poll_after = None
        if self._closing:
            return
        if self._busy:
            self._poll_after = self.root.after(650, self._poll)
            return
        try:
            snapshot = self._collect_snapshot()
        except Exception:
            _write_log("poll failed:\n" + traceback.format_exc())
            self._poll_after = self.root.after(1500, self._poll)
            return
        try:
            self._apply_snapshot(snapshot)
        except Exception:
            _write_log("snapshot apply failed:\n" + traceback.format_exc())
        self._poll_after = self.root.after(1200, self._poll)

    def _schedule_poll(self, delay_ms: int = 30) -> None:
        if self._closing:
            return
        if self._poll_after is not None:
            try:
                self.root.after_cancel(self._poll_after)
            except Exception:
                pass
        self._poll_after = self.root.after(max(0, int(delay_ms)), self._poll)

    def _apply_snapshot(self, snapshot: dict) -> None:
        self._snapshot = snapshot
        bridge = snapshot.get("bridge") or {}
        self._bridge_online = bool(bridge.get("online"))
        self._jobs = list(snapshot.get("jobs") or [])
        self._jobs_sorted = sorted(
            self._jobs, key=lambda job: float(job.get("started") or 0), reverse=True)
        active = next(
            (job for job in self._jobs_sorted
             if job.get("running") and job.get("script") == "bot/run_bot.py"),
            None,
        )
        old_active_id = self._active_job_id
        active_id = active.get("id") if active else None
        ids = {job.get("id") for job in self._jobs_sorted}
        if self._selected_job_id not in ids:
            self._selected_job_id = active_id or (
                self._jobs_sorted[0].get("id") if self._jobs_sorted else None)
        elif active_id is not None and active_id != old_active_id and (
                old_active_id is None or self._selected_job_id == old_active_id):
            self._selected_job_id = active_id
        self._active_job_id = active_id
        self._active_job = active
        self._selected_job = next(
            (job for job in self._jobs_sorted
             if job.get("id") == self._selected_job_id), None)

        if self._stopping and active is None:
            self._clear_stop_file()
            self._stopping = False
            self._stop_started_at = None

        self._update_hero()
        self._update_links()
        self._update_telemetry()
        self._update_jobs()
        self._update_log()
        self._update_controls()
        self._update_pulse()

    # ------------------------------------------------------------ UI updating
    def _update_hero(self) -> None:
        snapshot = self._snapshot or {}
        bridge = snapshot.get("bridge") or {}
        game = snapshot.get("game")
        active = self._active_job
        if self._busy:
            word = "准备中"
            color = AMBER
            chip = "BUSY"
            dot = AMBER
            sub = self._busy_message or "正在准备操作…"
            sub_color = AMBER
        elif active is not None and self._stopping:
            word = "正在停止"
            color = AMBER
            chip = "STOPPING"
            dot = AMBER
            start = float(active.get("started") or time.time())
            sub = f"JOB #{int(active.get('id', 0)):02d}  ·  {data.format_duration(time.time() - start)}"
            if self._stop_started_at and time.monotonic() - self._stop_started_at > STOP_TIMEOUT_SECONDS:
                sub += "  ·  停止标记已生效，若仍不退出可强制结束"
            sub_color = AMBER
        elif active is not None:
            word = "运行中"
            color = LIME
            if self.demo:
                chip = "PREVIEW"
            elif not game or not game.get("foreground") or not game.get("expected"):
                chip = "PAUSED"
            else:
                chip = "LIVE"
            dot = LIME
            start = float(active.get("started") or time.time())
            parts = [
                f"JOB #{int(active.get('id', 0)):02d}",
                data.format_duration(time.time() - start),
                str(active.get("name") or "run_bot"),
            ]
            warnings = []
            if not game:
                warnings.append("未检测到游戏窗口")
                dot = AMBER
            elif game.get("minimized"):
                warnings.append("游戏已最小化")
                dot = AMBER
            elif not game.get("foreground"):
                warnings.append("游戏失焦，切回游戏后继续输入")
                dot = AMBER
            elif not game.get("expected"):
                warnings.append(
                    f"尺寸 {game.get('width')}×{game.get('height')} 与本版不一致"
                )
                dot = AMBER
            sub = "  ·  ".join(parts)
            if warnings:
                sub += "  ·  " + " · ".join(warnings)
            sub_color = AMBER if warnings else MUTED
        else:
            word = "待机中"
            color = TEXT
            chip = "IDLE"
            dot = DIM
            if not bridge.get("online"):
                sub = "管理员桥未连接  ·  点击启动挂机时会请求 UAC"
            elif not game:
                sub = "未检测到游戏窗口  ·  启动游戏后再开始挂机"
            else:
                sub = "没有正在运行的挂机任务  ·  点击启动挂机开始"
            if self.demo:
                chip = "PREVIEW"
                dot = DIM
            sub_color = MUTED

        self.hero_status.configure(text=word, fg=color)
        self.hero_sub.configure(text=sub, fg=sub_color)
        self.hero_chip.configure(text=chip, fg={
            "LIVE": LIME, "PREVIEW": AMBER, "BUSY": AMBER,
            "STOPPING": AMBER, "IDLE": DIM, "PAUSED": AMBER,
        }.get(chip, DIM))
        self.hero_dot.configure(fg=dot)

    def _update_links(self) -> None:
        snapshot = self._snapshot or {}
        bridge = snapshot.get("bridge") or {}
        game = snapshot.get("game")
        assets = snapshot.get("assets") or {}
        solver = snapshot.get("solver") or {}
        active = self._active_job is not None

        if bridge.get("online"):
            pid = bridge.get("pid")
            text = f"在线  ·  PID {pid}" if pid else "在线"
            self._set_link("bridge", text, LIME, MUTED)
        else:
            self._set_link("bridge", "未连接", DIM, AMBER)

        if not game:
            self._set_link("game", "未检测到", AMBER, AMBER)
        else:
            width, height = game.get("width"), game.get("height")
            if game.get("minimized"):
                value = "已最小化"
                level_color = AMBER
            elif not game.get("expected"):
                value = f"{width}×{height}  ·  尺寸异常"
                level_color = AMBER
            elif game.get("foreground"):
                value = f"{width}×{height}  ·  前台"
                level_color = LIME
            else:
                value = f"{width}×{height}  ·  失焦"
                level_color = AMBER
            self._set_link("game", value, level_color, AMBER if level_color == AMBER else MUTED)

        solver_state = solver.get("state")
        if solver_state == "ready":
            self._set_link("solver", "就绪  ·  可选", LIME, MUTED)
        elif solver_state == "no_torch":
            self._set_link("solver", "缺少 PyTorch  ·  可选", AMBER, AMBER)
        elif solver_state in ("missing_model", "missing"):
            self._set_link("solver", "未安装  ·  可选", DIM, DIM)
        else:
            self._set_link("solver", "未知", DIM, DIM)

        if assets.get("nameplate"):
            self._set_link("nameplate", "已准备", LIME, MUTED)
        else:
            self._set_link("nameplate", "待截取", AMBER, AMBER)

        if self.demo:
            badge, badge_color = "DEMO", AMBER
        elif not bridge.get("online"):
            badge, badge_color = "OFFLINE", AMBER
        elif active and game and game.get("foreground") and game.get("expected"):
            badge, badge_color = "NOMINAL", LIME
        elif active:
            badge, badge_color = "PAUSED", AMBER
        else:
            badge, badge_color = "STANDBY", DIM
        self.link_badge.configure(text=badge, fg=badge_color)

    def _set_link(self, key: str, text: str, dot_color: str, value_color: str) -> None:
        dot, value = self.link_widgets[key]
        dot.configure(fg=dot_color)
        value.configure(text=text, fg=value_color)

    def _update_telemetry(self) -> None:
        snapshot = self._snapshot or {}
        live = snapshot.get("live")
        if not live:
            self.hp_meter.set(None)
            self.mp_meter.set(None)
            self.telemetry_meta.configure(text="NO DATA", fg=DIM)
            for value in self.stat_labels.values():
                value.configure(text="—", fg=DIM)
            return
        age = live.get("_age")
        active = self._active_job is not None
        if self.demo:
            meta, meta_color = "LIVE", LIME
        elif not active:
            if age is None:
                meta, meta_color = "RECENT", MUTED
            else:
                meta, meta_color = f"LAST · {data.format_duration(age)}", MUTED
        elif age is not None and age <= 4.5:
            meta, meta_color = "LIVE", LIME
        elif age is not None and age <= 11.0:
            meta, meta_color = f"LAG · {data.format_duration(age)}", AMBER
        else:
            meta = "NO SIGNAL" if age is None else f"NO SIGNAL · {data.format_duration(age)}"
            meta_color = AMBER
        self.telemetry_meta.configure(text=meta, fg=meta_color)
        self.hp_meter.set(live.get("hp"))
        self.mp_meter.set(live.get("mp"))
        self.stat_labels["floor"].configure(text=data.floor_label(live.get("floor")),
                                            fg=TEXT if active else MUTED)
        targets = live.get("same_floor_targets")
        self.stat_labels["targets"].configure(
            text="—" if targets is None else str(targets),
            fg=TEXT if active else MUTED,
        )
        self.stat_labels["action"].configure(
            text=data.state_label(live.get("state")),
            fg=TEXT if active else MUTED,
        )

    def _job_state(self, job: dict) -> tuple[str, str]:
        if job.get("running"):
            return "运行中", LIME
        code = job.get("exit_code")
        if code == 0:
            return "已完成", MUTED
        if code is None:
            return "已停止", MUTED
        return f"退出 {code}", RED

    def _update_jobs(self) -> None:
        snapshot = self._snapshot or {}
        bridge = snapshot.get("bridge") or {}
        online = bool(bridge.get("online"))
        jobs = self._jobs_sorted
        visible = jobs[:8]
        signature = (
            online,
            self._selected_job_id,
            self._active_job_id,
            tuple((job.get("id"), job.get("running"), job.get("exit_code"),
                   job.get("started"), job.get("script")) for job in visible),
        )
        if signature != self._jobs_sig:
            self._jobs_sig = signature
            self._render_jobs(visible, online)
        if not online:
            self.tasks_meta.configure(text="OFFLINE", fg=AMBER)
        elif not jobs:
            self.tasks_meta.configure(text="EMPTY", fg=DIM)
        elif len(jobs) > len(visible):
            self.tasks_meta.configure(
                text=f"{len(visible)} / {len(jobs)}", fg=DIM)
        else:
            self.tasks_meta.configure(text=f"{len(jobs)} JOB{'S' if len(jobs) != 1 else ''}",
                                      fg=DIM)

    def _render_jobs(self, jobs: list[dict], online: bool) -> None:
        for child in self.jobs_box.winfo_children():
            child.destroy()
        if not online:
            tk.Label(self.jobs_box, text="管理员桥未连接", bg=SURFACE, fg=AMBER,
                     font=self.fonts["body"]).pack(anchor="w", pady=px(6))
            return
        if not jobs:
            tk.Label(self.jobs_box, text="暂无任务记录", bg=SURFACE, fg=MUTED,
                     font=self.fonts["body"]).pack(anchor="w", pady=px(6))
            return
        for job in jobs:
            job_id = job.get("id")
            selected = job_id == self._selected_job_id
            bg = SURFACE_HI if selected else SURFACE
            row = tk.Frame(self.jobs_box, bg=bg)
            row.pack(fill="x", pady=(px(0.5), px(0.5)))
            tk.Frame(row, bg=LIME if selected else bg, width=px(2)).pack(
                side="left", fill="y")
            content = tk.Frame(row, bg=bg)
            content.pack(side="left", fill="x", expand=True,
                         padx=(px(8), px(2)), pady=px(4))
            tk.Label(content, text=f"#{int(job_id):02d}", bg=bg,
                     fg=TEXT if selected else MUTED,
                     font=self.fonts["mono_bold"]).pack(side="left")
            tk.Label(content, text=str(job.get("name") or "run_bot"), bg=bg,
                     fg=DIM, font=self.fonts["small"]).pack(
                         side="left", padx=(px(7), 0))
            state, state_color = self._job_state(job)
            tk.Label(content, text=state, bg=bg, fg=state_color,
                     font=self.fonts["small_bold"]).pack(side="right")
            tk.Label(content, text=data.format_short_clock(job.get("started")), bg=bg,
                     fg=DIM, font=self.fonts["mono"]).pack(
                         side="right", padx=(0, px(10)))
            for widget in (row, content, *content.winfo_children()):
                try:
                    widget.configure(cursor="hand2")
                    widget.bind("<Button-1>",
                                lambda _event, jid=job_id: self._select_job(jid))
                except tk.TclError:
                    pass

    def _select_job(self, job_id) -> None:
        if job_id == self._selected_job_id:
            return
        self._selected_job_id = job_id
        self._jobs_sig = None
        self._log_sig = None
        self._schedule_poll(15)

    def _update_log(self) -> None:
        snapshot = self._snapshot or {}
        job = self._selected_job
        bridge = snapshot.get("bridge") or {}
        if job is None:
            if not bridge.get("online"):
                meta_text, meta_color = "OFFLINE", AMBER
            else:
                meta_text, meta_color = "无任务", DIM
            lines = []
        else:
            state, state_color = self._job_state(job)
            meta_text, meta_color = f"JOB #{int(job.get('id', 0)):02d}  ·  {state}", state_color
            if self.demo:
                lines = list(snapshot.get("logs") or [])
            else:
                lines = data.tail_log_file(job.get("log"), max_bytes=200_000,
                                           max_lines=80)
        self.log_meta.configure(text=meta_text, fg=meta_color)
        signature = (job.get("id") if job else None, tuple(lines))
        if signature == self._log_sig:
            return
        self._log_sig = signature
        widget = self.log_text
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        if not lines:
            widget.insert("end", "暂无日志内容。" if job else "等待任务或管理员桥连接。\n",
                          "dim")
        else:
            for line in lines:
                match = re.match(r"^(\d{2}:\d{2}:\d{2})\s+(.*)$", line)
                if match:
                    message = match.group(2)
                    widget.insert("end", match.group(1) + "  ", "time")
                else:
                    message = line
                lower = message.lower()
                if any(token in lower for token in (
                    "error", "failed", "traceback", "exception",
                    "left supported floor", "ground recovery failed",
                    "descent from top failed",
                )):
                    tag = "error"
                elif any(token in lower for token in (
                    "warn", "lie detector", "stop requested", "stopped",
                    "foreground lost", "timeout", "retry", "crashed",
                )):
                    tag = "warn"
                elif any(token in lower for token in (
                    "started", "resuming", "confirmed", "completed",
                    "success", "recovered", "level up",
                )):
                    tag = "ok"
                else:
                    tag = "normal"
                widget.insert("end", message + "\n", tag)
        widget.configure(state="disabled")
        widget.see("end")

    def _update_controls(self) -> None:
        snapshot = self._snapshot or {}
        game = snapshot.get("game")
        active = self._active_job is not None
        busy = self._busy is not None
        self.start_button.set_enabled(not busy and not active)
        self.stop_button.set_enabled(not busy and active and not self._stopping)
        self.stop_button.set_text("正在停止…" if self._stopping else "停止挂机")
        force_ready = (
            active and self._stopping and self._stop_started_at is not None
            and time.monotonic() - self._stop_started_at >= STOP_TIMEOUT_SECONDS
        )
        self.force_button.set_enabled(not busy and force_ready)
        self.return_button.set_enabled(not busy and bool(game))
        self.tuning_button.set_enabled(not busy)
        self.chat_button.set_enabled(not busy)
        self.keybind_button.set_enabled(not busy)
        self.footer_env.set_enabled(not busy)
        self.footer_capture.set_enabled(not busy and not active)
        self.footer_logs.set_enabled(True)
        self.footer_docs.set_enabled(True)

    def _update_pulse(self) -> None:
        active = self._active_job is not None
        game = (self._snapshot or {}).get("game")
        if active and game and game.get("foreground") and game.get("expected"):
            self.link_pulse.set_state(1.0, LIME)
        elif active:
            self.link_pulse.set_state(0.28, AMBER)
        else:
            self.link_pulse.set_state(0.0, BORDER)

    # --------------------------------------------------------------- animation
    def _clock_tick(self) -> None:
        if self._closing:
            return
        now = datetime.now()
        weekdays = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
        self.clock_label.configure(text=now.strftime("%H:%M:%S"))
        self.date_label.configure(text=f"{now.strftime('%Y.%m.%d')}  ·  {weekdays[now.weekday()]}")
        self.root.after(250, self._clock_tick)

    def _animate(self) -> None:
        if self._closing:
            return
        self.link_pulse.advance(0.085)
        self.root.after(85, self._animate)

    # ------------------------------------------------------------------ tasks
    def _post(self, message: str) -> None:
        self._events.put(("progress", message))

    def _begin_task(self, name: str, worker, initial_message: str) -> None:
        if self._busy or self._closing:
            return
        self._busy = name
        self._busy_message = initial_message
        self._update_controls()
        self._update_hero()

        def target():
            try:
                result = worker()
            except Exception:
                result = {"status": "exception", "message": traceback.format_exc()}
            self._events.put(("done", name, result))

        threading.Thread(target=target, name=f"panel-{name}", daemon=True).start()

    def _drain_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "progress" and self._busy:
                self._busy_message = str(event[1])
                self._update_hero()
            elif kind == "done":
                _, name, result = event
                self._busy = None
                self._busy_message = ""
                try:
                    self._handle_task_done(name, result)
                except Exception:
                    _write_log("task result failed:\n" + traceback.format_exc())
                    self._dialog(
                        "内部错误", "处理任务结果时发生错误，详细信息已写入 panel 日志。",
                        details=traceback.format_exc(), kicker="CONTROL ROOM / ERROR",
                        accent=RED,
                    )
                self._update_controls()
                self._update_hero()
                self._schedule_poll(40)
        self.root.after(90, self._drain_events)

    def _worker_start(self) -> dict:
        self._post("检查名牌、界面模板与游戏窗口…")
        if not (ROOT / "bot" / "nameplate.png").is_file():
            return {
                "status": "blocked", "reason": "nameplate",
                "message": "还没有可用的角色名牌模板。需要用当前角色截取一次。",
            }
        missing = [name for name in ("lie_detector.png", "lie_success_dialog.png")
                   if not (ROOT / "bot" / name).is_file()]
        if missing:
            return {
                "status": "blocked", "reason": "templates",
                "message": "仓库缺少界面模板：" + ", ".join(missing),
            }
        game = data.detect_game_window()
        if not game:
            return {
                "status": "blocked", "reason": "game",
                "message": "未检测到游戏窗口。请启动《冒险岛怀旧服》后重试。",
            }
        if game.get("minimized"):
            return {
                "status": "blocked", "reason": "game_minimized",
                "message": "游戏窗口当前已最小化。请先还原游戏窗口，再点击启动挂机。",
            }
        if not game.get("expected"):
            return {
                "status": "blocked", "reason": "size",
                "message": (
                    f"当前游戏客户区为 {game.get('width')}×{game.get('height')}，"
                    "本版要求抓屏尺寸为 2049×1152（1366×768 逻辑分辨率 + 150% 缩放）。"
                ),
            }

        self._post("正在运行环境自检…")
        try:
            check = data.run_check_setup(timeout=60)
        except Exception as exc:
            return {"status": "blocked", "reason": "preflight",
                    "message": f"环境自检无法完成：{exc}"}
        if check.returncode != 0:
            return {
                "status": "blocked", "reason": "preflight",
                "message": "环境自检未通过。请先解决下方问题。",
                "details": ((check.stdout or "") + "\n" + (check.stderr or "")).strip(),
            }

        try:
            bridge = data.bridge_snapshot(timeout=1.2)
            if not bridge.get("online"):
                self._post("请求管理员权限。如弹出 UAC 窗口，请点“是”。")
                _, output = data.launch_admin_bridge()
                bridge = data.bridge_snapshot(timeout=1.5)
                if not bridge.get("online"):
                    return {
                        "status": "blocked", "reason": "bridge",
                        "message": "管理员桥未能启动。可能是 UAC 被取消，或端口 8766 被其他程序占用。",
                        "details": output.strip(),
                    }
            else:
                bridge = data.bridge_snapshot(timeout=1.5)
            running = [
                job for job in bridge.get("jobs", [])
                if job.get("running") and job.get("script") == "bot/run_bot.py"
            ]
            if running:
                job = max(running, key=lambda item: float(item.get("started") or 0))
                return {
                    "status": "blocked", "reason": "already_running",
                    "message": f"已经有一个挂机任务在运行（Job #{int(job.get('id', 0)):02d}）。",
                }
            try:
                data.STOP_FILE.unlink(missing_ok=True)
            except OSError as exc:
                return {
                    "status": "blocked", "reason": "stopfile",
                    "message": f"无法清除旧的停止标记：{exc}",
                }
            self._post("提交挂机任务…")
            try:
                started = data.bridge_rpc(
                    "run", script="bot/run_bot.py",
                    args=(tuning.controller_args()
                          + keybinds.controller_args()
                          + chat_config.controller_args()),
                    timeout=5.0,
                )
            except data.BridgeError as exc:
                return {
                    "status": "blocked", "reason": "bridge",
                    "message": "管理员桥拒绝了启动请求。", "details": str(exc),
                }
            job_id = int(started.get("id"))
            self._post("确认任务已经启动…")
            time.sleep(1.6)
            try:
                listing = data.bridge_rpc("list", timeout=2.0)
            except data.BridgeError as exc:
                return {
                    "status": "started", "job_id": job_id,
                    "message": f"任务请求已提交，但暂时无法确认状态：{exc}",
                }
            job = next((item for item in listing.get("jobs", [])
                        if item.get("id") == job_id), None)
            if job and job.get("running"):
                return {"status": "started", "job_id": job_id}
            details = ""
            if job:
                details = "\n".join(data.tail_log_file(job.get("log"), max_lines=25))
            return {
                "status": "blocked", "reason": "exited",
                "message": f"任务 #{job_id:02d} 在启动后立即退出。",
                "details": details,
            }
        except data.BridgeError as exc:
            return {
                "status": "blocked", "reason": "bridge",
                "message": "与管理员桥通信失败。", "details": str(exc),
            }

    def _worker_check(self) -> dict:
        self._post("正在运行完整环境自检…")
        try:
            result = data.run_check_setup(timeout=60)
        except Exception as exc:
            return {"status": "error", "message": str(exc)}
        return {
            "status": "checked",
            "returncode": result.returncode,
            "output": ((result.stdout or "") + "\n" + (result.stderr or "")).strip(),
        }

    def _worker_capture(self) -> dict:
        self._post("正在打开名牌截取窗口。请在游戏画面中框选角色名字，然后按 Enter…")
        tool = ROOT / "tools" / "capture_nameplate.py"
        try:
            result = subprocess.run(
                [sys.executable, "-u", str(tool)], cwd=str(ROOT),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            return {"status": "error", "message": str(exc)}
        output = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
        if result.returncode == 0 and (ROOT / "bot" / "nameplate.png").is_file():
            return {"status": "captured"}
        return {
            "status": "failed",
            "message": "名牌截取未完成。（需要游戏窗口可见；截取窗口可用 C 或 Esc 取消。）",
            "details": output,
        }

    def _worker_force(self) -> dict:
        self._post("正在强制结束任务…")
        snapshot = data.bridge_snapshot(timeout=1.2)
        if not snapshot.get("online"):
            return {"status": "error", "message": "管理员桥未连接。"}
        running = [
            job for job in snapshot.get("jobs", [])
            if job.get("running") and job.get("script") == "bot/run_bot.py"
        ]
        if not running:
            return {"status": "not_running"}
        job = max(running, key=lambda item: float(item.get("started") or 0))
        try:
            data.bridge_rpc("kill", id=job.get("id"), timeout=10.0)
        except data.BridgeError as exc:
            return {"status": "error", "message": str(exc)}
        return {"status": "killed", "job_id": job.get("id")}

    def _handle_task_done(self, name: str, result: dict) -> None:
        status = result.get("status")
        if status == "exception":
            message = result.get("message") or ""
            _write_log(f"worker {name} failed:\n{message}")
            self._dialog(
                "内部错误", "面板任务执行时发生异常。", details=message,
                kicker="CONTROL ROOM / ERROR", accent=RED,
            )
            return
        if name == "start":
            self._handle_start_result(result)
        elif name == "check":
            if status == "checked":
                ok = result.get("returncode") == 0
                self._dialog(
                    "环境自检通过" if ok else "环境自检未通过",
                    "自检已完成。下方是完整输出。" if ok else
                    "自检发现问题，请先解决后再启动挂机。",
                    details=result.get("output") or "(没有输出)",
                    kicker="CONTROL ROOM / PREFLIGHT", accent=LIME if ok else AMBER,
                )
            else:
                self._dialog(
                    "环境自检失败", result.get("message") or "自检进程未能完成。",
                    kicker="CONTROL ROOM / PREFLIGHT", accent=RED,
                )
        elif name == "capture":
            if status == "captured":
                self._dialog(
                    "名牌模板已更新", "已保存新的 bot\\nameplate.png。现在可以再次启动挂机。",
                    kicker="CONTROL ROOM / NAMEPLATE", accent=LIME,
                )
            elif status == "failed":
                self._dialog(
                    "名牌截取失败", result.get("message") or "截取未完成。",
                    details=result.get("details") or None,
                    kicker="CONTROL ROOM / NAMEPLATE", accent=AMBER,
                )
            else:
                self._dialog(
                    "无法截取名牌", result.get("message") or "截取工具未能启动。",
                    kicker="CONTROL ROOM / NAMEPLATE", accent=RED,
                )
        elif name == "force":
            if status == "killed":
                self._stopping = False
                self._stop_started_at = None
                self._clear_stop_file()
            elif status == "not_running":
                self._stopping = False
                self._stop_started_at = None
                self._clear_stop_file()
            else:
                self._dialog(
                    "无法强制结束", result.get("message") or "请稍后重试。",
                    kicker="CONTROL ROOM / ERROR", accent=RED,
                )
        # Update UI immediately; the next poll is scheduled by _drain_events.
        if self._snapshot:
            self._apply_snapshot(self._snapshot)

    def _handle_start_result(self, result: dict) -> None:
        status = result.get("status")
        if status == "started":
            job_id = result.get("job_id")
            if job_id is not None:
                self._selected_job_id = job_id
                self._jobs_sig = None
                self._log_sig = None
            # Clear the panel from the foreground so the game receives input.
            data.focus_game_window()
            return
        reason = result.get("reason", "error")
        message = result.get("message") or "无法启动挂机任务。"
        details = result.get("details") or None
        if reason == "nameplate":
            choice = self._dialog(
                "需要准备角色名牌", message + "\n\n现在就截取吗？",
                buttons=[("稍后", "cancel", "secondary"),
                         ("现在截取", "capture", "primary")],
                default="capture", kicker="CONTROL ROOM / NAMEPLATE", accent=AMBER,
            )
            if choice == "capture":
                self._begin_task("capture", self._worker_capture,
                                 "正在准备名牌截取窗口…")
            return
        titles = {
            "templates": "界面模板缺失",
            "game": "未检测到游戏窗口",
            "game_minimized": "游戏窗口已最小化",
            "size": "游戏窗口尺寸不匹配",
            "preflight": "环境自检未通过",
            "bridge": "管理员桥未能启动",
            "already_running": "任务已在运行",
            "exited": "任务启动后立即退出",
            "stopfile": "旧的停止标记未清除",
        }
        self._dialog(
            titles.get(reason, "无法启动挂机任务"), message, details=details,
            kicker="CONTROL ROOM / START", accent=AMBER if reason in (
                "already_running", "nameplate", "size", "game") else RED,
        )

    def _clear_stop_file(self) -> None:
        try:
            data.STOP_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    # ---------------------------------------------------------------- actions
    def _on_tuning(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy:
            return
        warning = None
        try:
            values = tuning.load_tuning_file(tuning.TUNING_FILE)
        except FileNotFoundError:
            values = tuning.default_values()
        except (OSError, tuning.TuningError) as exc:
            values = tuning.default_values()
            warning = f"现有设置文件无法读取，已显示默认值：{exc}"
            _write_log("load tuning failed: " + str(exc))
        dialog = TuningDialog(self, values, warning=warning)
        self.root.wait_window(dialog)
        if not dialog.result:
            return
        if self._active_job is not None:
            message = (
                "阈值与循环设置已保存。\n\n"
                "由本版面板启动、带实时设置参数的任务会立即读取；更早启动的"
                "任务需要停止后重新启动一次。切回游戏后设置才会进入控制器"
                "主循环。"
            )
        else:
            message = "阈值与循环设置已保存。\n\n下次点击“启动挂机”时会使用这些值。"
        self._dialog("设置已保存", message, kicker="CONTROL ROOM / TUNING",
                     accent=LIME)

    def _on_keybinds(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy:
            return
        warning = None
        try:
            values = keybinds.load_keybinds_file(keybinds.KEYBINDS_FILE)
        except FileNotFoundError:
            values = keybinds.default_values()
        except (OSError, keybinds.KeybindError) as exc:
            values = keybinds.default_values()
            warning = f"现有键位文件无法读取，已显示默认值：{exc}"
            _write_log("load keybinds failed: " + str(exc))
        dialog = KeybindDialog(self, values, warning=warning)
        self.root.wait_window(dialog)
        if not dialog.result:
            return
        if self._active_job is not None:
            message = (
                "键位与 Buff 设置已保存。\n\n"
                "由本版面板启动、带实时设置参数的任务会立即读取并释放旧按键；"
                "更早启动的任务需要停止后重新启动一次。"
            )
        else:
            message = "键位与 Buff 设置已保存。\n\n下次点击“启动挂机”时会使用这些值。"
        self._dialog("设置已保存", message, kicker="CONTROL ROOM / KEYBINDS",
                     accent=LIME)

    def _on_chat_settings(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy:
            return
        warning = None
        try:
            values = chat_config.load_chat_settings(chat_config.CHAT_SETTINGS_FILE)
        except FileNotFoundError:
            values = chat_config.validate_chat_settings()
        except (OSError, chat_config.ChatSettingsError) as exc:
            values = chat_config.validate_chat_settings()
            warning = f"现有聊天设置无法读取，已显示默认值：{exc}"
            _write_log("load chat settings failed: " + str(exc))
        dialog = ChatSettingsDialog(self, values, warning=warning)
        self.root.wait_window(dialog)
        if not dialog.result:
            return
        if self._active_job is not None:
            message = (
                "聊天与组队设置已保存。\n\n"
                "由本版面板启动且带聊天设置参数的任务会在返回游戏后读取；"
                "更早启动的任务需要重启一次。API 密钥只保存在本机，未写入日志。"
            )
        else:
            message = (
                "聊天与组队设置已保存。\n\n"
                "下次点击“启动挂机”时生效；请确认已经填写可用的 DeepSeek API 密钥。"
            )
        self._dialog("设置已保存", message, kicker="CONTROL ROOM / CHAT",
                     accent=LIME)

    def _on_start(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy:
            return
        self._begin_task("start", self._worker_start, "准备启动挂机任务…")

    def _on_stop(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy or self._active_job is None:
            return
        try:
            data.STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
            data.STOP_FILE.write_text("", encoding="ascii")
        except OSError as exc:
            self._dialog(
                "无法发送停止信号", f"写入 bot\\STOP 失败：{exc}",
                kicker="CONTROL ROOM / ERROR", accent=RED,
            )
            return
        self._stopping = True
        self._stop_started_at = time.monotonic()
        self._update_controls()
        self._update_hero()
        self._schedule_poll(200)

    def _on_force(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._busy or self._active_job is None or not self._stopping:
            return
        if self._stop_started_at is None or (
                time.monotonic() - self._stop_started_at < STOP_TIMEOUT_SECONDS):
            return
        choice = self._dialog(
            "强制结束挂机任务",
            "停止标记已等待超过 8 秒仍未退出。强制结束会直接终止进程，"
            "可能来不及释放仍按住的按键。要继续吗？",
            buttons=[("取消", "cancel", "secondary"),
                     ("强制结束", "force", "danger")],
            default="cancel", kicker="CONTROL ROOM / FORCE STOP", accent=RED,
        )
        if choice != "force":
            return
        self._begin_task("force", self._worker_force, "正在强制结束任务…")

    def _on_env_check(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        self._begin_task("check", self._worker_check, "正在运行完整环境自检…")

    def _on_capture(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if self._active_job is not None:
            self._dialog(
                "任务运行中", "为避免抢占游戏焦点，请先停止挂机任务，再重新截取名牌。",
                kicker="CONTROL ROOM / NAMEPLATE", accent=AMBER,
            )
            return
        self._begin_task("capture", self._worker_capture,
                         "正在准备名牌截取窗口…")

    def _on_logs(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        try:
            data.LOG_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(data.LOG_DIR))
        except Exception as exc:
            self._dialog("无法打开日志文件夹", str(exc),
                         kicker="CONTROL ROOM / ERROR", accent=RED)

    def _on_docs(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        try:
            os.startfile(str(ROOT / "docs" / "BOUNDARIES.md"))
        except Exception as exc:
            self._dialog("无法打开应用边界文档", str(exc),
                         kicker="CONTROL ROOM / ERROR", accent=RED)

    def _on_return_game(self) -> None:
        if self.demo:
            self._demo_notice()
            return
        if not data.focus_game_window():
            self._dialog(
                "未检测到游戏窗口", "请确认游戏已启动且未被最小化。",
                kicker="CONTROL ROOM / GAME", accent=AMBER,
            )

    # -------------------------------------------------------------- developer
    def _auto_screenshot(self) -> None:
        if self._closing:
            return
        try:
            self.root.attributes("-topmost", True)
            self.root.update()
            time.sleep(0.18)
            self.root.update_idletasks()
            hwnd = _top_hwnd(self.root)
            rect = data.visible_window_rect(hwnd)
            if not rect:
                raise RuntimeError("window rectangle unavailable")
            from PIL import ImageGrab
            image = ImageGrab.grab(bbox=rect, all_screens=True)
            path = Path(self.screenshot).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(path))
        except Exception:
            _write_log("screenshot failed:\n" + traceback.format_exc())
        finally:
            try:
                self.root.attributes("-topmost", False)
            except tk.TclError:
                pass
            self._close_now()

    def _report_callback_exception(self, exc, value, tb) -> None:
        text = "".join(traceback.format_exception(exc, value, tb))
        _write_log("tk callback failed:\n" + text)
        try:
            self._dialog(
                "内部错误", "控制面板发生了错误，详细信息已写入 dashboard 日志。",
                details=text, kicker="CONTROL ROOM / ERROR", accent=RED,
            )
        except Exception:
            pass


def _acquire_single_instance():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [
        ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    ]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return 0, False
    return int(handle), ctypes.get_last_error() == 183


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Maple Auto control-room panel")
    parser.add_argument("--demo", action="store_true",
                        help="use synthetic demo data; actions have no effect")
    parser.add_argument("--screenshot", metavar="PATH", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    data.enable_dpi_awareness()
    data.set_app_user_model_id(APP_ID)
    handle, existing = _acquire_single_instance()
    if existing:
        hwnd = data.user32.FindWindowW(None, APP_TITLE)
        if hwnd:
            data.focus_window(int(hwnd))
        return 0

    global SCALE
    SCALE = max(1.0, data.current_dpi() / 96.0)
    try:
        ControlRoom(demo=args.demo, screenshot=args.screenshot).root.mainloop()
    except Exception as exc:
        text = traceback.format_exc()
        _write_log("startup failed:\n" + text)
        try:
            ctypes.windll.user32.MessageBoxW(
                0, f"Maple Auto 无法启动：\n{exc}", APP_TITLE, 0x10,
            )
        except Exception:
            print(text, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
