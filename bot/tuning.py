"""Shared tuning values for the controller and the control-room panel.

The panel writes these values to ``bot/tuning.json`` and a controller started
with ``--settings`` reloads the file while it runs.  Values are deliberately
limited to safe, user-facing knobs: potion trigger percentages and repeat
intervals.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

TUNING_FILE = Path(__file__).resolve().parent / "tuning.json"
TUNING_VERSION = 1

SECTION_THRESHOLDS = "threshold"
SECTION_LOOPS = "loop"
SECTIONS = (
    (SECTION_THRESHOLDS, "TRIGGER THRESHOLDS", "触发阈值"),
    (SECTION_LOOPS, "LOOP TIMERS", "循环时长"),
)


class TuningError(ValueError):
    """A tuning value is missing, malformed, or outside its safe range."""


@dataclass(frozen=True)
class TuningField:
    key: str
    label: str
    hint: str
    kind: str
    default: int | float
    minimum: int | float
    maximum: int | float
    unit: str
    step: int | float
    section: str

    def parse(self, raw: Any) -> int | float:
        if isinstance(raw, bool):
            raise TuningError(f"{self.label}必须是数字")
        try:
            if self.kind == "int":
                if isinstance(raw, str):
                    text = raw.strip()
                    if not text:
                        raise ValueError
                    value = int(text)
                else:
                    value = int(raw)
                    if value != raw:
                        raise ValueError
            else:
                value = float(raw)
        except (TypeError, ValueError):
            raise TuningError(f"{self.label}必须是数字") from None
        if isinstance(value, float) and not math.isfinite(value):
            raise TuningError(f"{self.label}必须是有限数字")
        if value < self.minimum or value > self.maximum:
            unit = f" {self.unit}" if self.unit else ""
            raise TuningError(
                f"{self.label}必须在 {self.format(self.minimum)}–"
                f"{self.format(self.maximum)}{unit} 之间"
            )
        return value

    def format(self, value: Any) -> str:
        if self.kind == "int":
            return str(int(value))
        return f"{float(value):g}"


TUNING_FIELDS = (
    TuningField("hp_potion", "红药阈值", "HP 不高于此值时喝红药",
                "int", 50, 1, 100, "%", 1, SECTION_THRESHOLDS),
    TuningField("mp_potion", "蓝药阈值", "MP 不高于此值时喝蓝药；0 表示 MP 为 0 时触发",
                "int", 0, 0, 100, "%", 1, SECTION_THRESHOLDS),
    TuningField("defense_buff_interval", "防御 buff 周期", "按数字键 1 刷新防御 buff 的间隔",
                "float", 240.0, 30.0, 3600.0, "秒", 10, SECTION_LOOPS),
    TuningField("loot_sweep_interval", "定时拾取周期",
                "每隔该时间清扫当前平台；底层仍做原地补拾",
                "float", 60.0, 10.0, 600.0, "秒", 5, SECTION_LOOPS),
    TuningField("loot_sweep_coverage", "整层扫描比例",
                "按平台宽度居中扫描，左右各留等比例安全边距；默认 80%，即两端各留 10%",
                "int", 80, 50, 100, "%", 5, SECTION_LOOPS),
    TuningField("hp_probe_interval", "红药探测周期", "底层坐下时试按红药的间隔",
                "float", 10.0, 2.0, 300.0, "秒", 1, SECTION_LOOPS),
    TuningField("floor_dwell", "换层停留", "在同一层挂机的最短停留",
                "float", 45.0, 5.0, 3600.0, "秒", 5, SECTION_LOOPS),
    TuningField("empty_switch", "空层切换", "同层无目标多久后提前换层；0 表示关闭",
                "float", 4.0, 0.0, 600.0, "秒", 1, SECTION_LOOPS),
    TuningField("pickup_interval", "拾取间隔", "自动拾取 Z 连按之间的间隔",
                "float", 0.45, 0.1, 5.0, "秒", 0.05, SECTION_LOOPS),
    TuningField("capture_interval", "周期截图间隔",
                "0 表示只在启动/升级/失败等事件截图；大于 0 时按此间隔周期截图",
                "float", 0.0, 0.0, 3600.0, "秒", 30, SECTION_LOOPS),
    TuningField("capture_limit_mb", "截图空间上限",
                "截图目录总大小超过上限后自动删除最早截图（至少保留最新一张）",
                "int", 256, 32, 4096, "MB", 32, SECTION_LOOPS),
)

FIELD_BY_KEY = {field.key: field for field in TUNING_FIELDS}
DEFAULT_TUNING = {field.key: field.default for field in TUNING_FIELDS}


def validate_tuning(raw: Mapping[str, Any] | None = None) -> dict[str, int | float]:
    """Validate a complete or partial mapping and fill missing keys with defaults."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise TuningError("调参设置必须是对象")
    return {
        field.key: field.parse(raw.get(field.key, field.default))
        for field in TUNING_FIELDS
    }


def default_values() -> dict[str, int | float]:
    return validate_tuning()


def load_tuning_file(path: str | os.PathLike) -> dict[str, int | float]:
    """Read a tuning JSON file.  Missing keys fall back to defaults."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TuningError("调参文件不是有效 JSON") from exc
    except UnicodeError as exc:
        raise TuningError("调参文件不是 UTF-8 文本") from exc
    if not isinstance(raw, dict):
        raise TuningError("调参文件格式不正确")
    return validate_tuning(raw)


def write_tuning_file(path: str | os.PathLike,
                      values: Mapping[str, Any]) -> dict[str, int | float]:
    """Atomically persist validated tuning values for the controller."""
    full = validate_tuning(values)
    payload = {"version": TUNING_VERSION, **full}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    try:
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
    return full


def controller_args() -> list[str]:
    """Arguments that let the panel's controller follow the tuning file live."""
    return ["--settings", str(TUNING_FILE)]
