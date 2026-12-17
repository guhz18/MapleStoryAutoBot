"""User-editable key bindings and buff cycling settings.

The game outputs are separated into logical actions (left/right/jump/attacks,
potion/pickup/sit keys and a list of buff keys).  Legacy controller call sites
still use historical aliases such as ``ctrl``/``x``/``c``/``alt``; ``BindingIO``
translates those aliases through this configuration so every output follows the
same user-editable mapping.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

KEYBINDS_FILE = Path(__file__).resolve().parent / "keybinds.json"
KEYBINDS_VERSION = 1
MAX_BUFFS = 16
MIN_BUFF_INTERVAL = 5.0
MAX_BUFF_INTERVAL = 3600.0

SECTION_COMBAT = "combat"
SECTION_SAFETY = "safety"
SECTIONS = (
    (SECTION_COMBAT, "COMBAT OUTPUTS", "战斗与移动"),
    (SECTION_SAFETY, "SAFETY OUTPUTS", "药水、拾取与休息"),
)


class KeybindError(ValueError):
    """A key-binding value is missing, malformed, or conflicts with another."""


@dataclass(frozen=True)
class KeybindField:
    key: str
    label: str
    hint: str
    default: str
    section: str


KEYBIND_FIELDS = (
    KeybindField("left", "左移", "按住左方向键", "left", SECTION_COMBAT),
    KeybindField("right", "右移", "按住右方向键", "right", SECTION_COMBAT),
    KeybindField("up", "上移/爬绳", "按住上方向键", "up", SECTION_COMBAT),
    KeybindField("down", "下移/下绳", "按住下方向键", "down", SECTION_COMBAT),
    KeybindField("jump", "跳跃", "跳跃键，也用于下跳组合", "alt", SECTION_COMBAT),
    KeybindField("normal_attack", "普通攻击", "普通攻击键", "ctrl", SECTION_COMBAT),
    KeybindField("strong_attack", "强力攻击", "强力攻击键", "x", SECTION_COMBAT),
    KeybindField("group_attack", "群体攻击", "群体攻击键", "c", SECTION_COMBAT),
    KeybindField("hp_potion", "HP 药水", "喝红药的安全键", "delete", SECTION_SAFETY),
    KeybindField("mp_potion", "MP 药水", "喝蓝药的安全键", "insert", SECTION_SAFETY),
    KeybindField("pickup", "拾取", "安全层自动拾取键", "z", SECTION_SAFETY),
    KeybindField("sit", "坐下/起身", "休息与恢复键", "=", SECTION_SAFETY),
)
FIELD_BY_KEY = {field.key: field for field in KEYBIND_FIELDS}

_LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")
_DIGITS = tuple("0123456789")
_NAMED = (
    "left", "right", "up", "down", "ctrl", "alt", "shift", "space",
    "insert", "delete", "home", "end", "pgup", "pgdn", "=", "-",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f10", "f11", "f12",
)
# These are exactly the names supported by bot.winio.VK, minus escape/enter/f9.
KEY_OPTIONS = _NAMED + _LETTERS + _DIGITS
_ALLOWED = frozenset(KEY_OPTIONS)
_ALIASES = {
    "arrowleft": "left", "arrowright": "right",
    "arrowup": "up", "arrowdown": "down",
    "control": "ctrl", "ctl": "ctrl",
    "del": "delete", "ins": "insert",
    "spacebar": "space",
    "pageup": "pgup", "pagedown": "pgdn",
}


def normalize_key(value: Any) -> str:
    """Validate one key name from the set supported by ``GameIO.VK``."""
    if not isinstance(value, str):
        raise KeybindError("键位必须是文本")
    text = value.strip().lower()
    if not text:
        raise KeybindError("键位不能为空")
    text = _ALIASES.get(text, text)
    if text not in _ALLOWED:
        raise KeybindError(
            f"不支持的键位“{value}”；可用方向键、ctrl/alt/shift、"
            "insert/delete、字母、数字或 = / -"
        )
    return text


@dataclass(frozen=True)
class BuffBinding:
    """One periodically refreshed buff: its key and independent interval."""

    name: str
    key: str
    interval: float


DEFAULT_BUFFS = (BuffBinding("防御", "1", 240.0),)


@dataclass(frozen=True)
class KeyBindings:
    keys: Mapping[str, str]
    buffs: tuple[BuffBinding, ...] = ()

    def key(self, name: str) -> str:
        return self.keys[name]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": KEYBINDS_VERSION,
            "keys": {field.key: self.keys[field.key] for field in KEYBIND_FIELDS},
            "buffs": [
                {"name": buff.name, "key": buff.key, "interval": buff.interval}
                for buff in self.buffs
            ],
        }


def default_values() -> KeyBindings:
    return KeyBindings(
        keys={field.key: field.default for field in KEYBIND_FIELDS},
        buffs=DEFAULT_BUFFS,
    )


def _parse_buff(raw: Any, index: int) -> BuffBinding:
    if not isinstance(raw, Mapping):
        raise KeybindError(f"第 {index} 个 Buff 格式不正确")
    key_raw = raw.get("key")
    if key_raw is None:
        raise KeybindError(f"第 {index} 个 Buff 缺少键位")
    key = normalize_key(key_raw)
    name_raw = raw.get("name", "")
    if not isinstance(name_raw, str):
        raise KeybindError(f"第 {index} 个 Buff 名称必须是文本")
    name = name_raw.strip() or f"Buff {index}"
    if len(name) > 32:
        raise KeybindError(f"第 {index} 个 Buff 名称不能超过 32 个字符")
    interval_raw = raw.get("interval")
    if interval_raw is None:
        raise KeybindError(f"第 {index} 个 Buff 缺少循环周期")
    if isinstance(interval_raw, bool):
        raise KeybindError(f"第 {index} 个 Buff 周期必须是数字")
    try:
        interval = float(interval_raw)
    except (TypeError, ValueError):
        raise KeybindError(f"第 {index} 个 Buff 周期必须是数字") from None
    if not math.isfinite(interval):
        raise KeybindError(f"第 {index} 个 Buff 周期必须是有限数字")
    if not (MIN_BUFF_INTERVAL <= interval <= MAX_BUFF_INTERVAL):
        raise KeybindError(
            f"第 {index} 个 Buff 周期必须在 {MIN_BUFF_INTERVAL:g}–"
            f"{MAX_BUFF_INTERVAL:g} 秒之间"
        )
    return BuffBinding(name, key, interval)


def validate_keybinds(raw: Mapping[str, Any] | None = None) -> KeyBindings:
    """Validate a complete or partial mapping and fill defaults."""
    if isinstance(raw, KeyBindings):
        return raw
    if raw is None:
        return default_values()
    if not isinstance(raw, Mapping):
        raise KeybindError("键位设置必须是对象")

    raw_keys = raw.get("keys")
    if raw_keys is None:
        raw_keys = {}
    if not isinstance(raw_keys, Mapping):
        raise KeybindError("keys 必须是对象")
    keys: dict[str, str] = {}
    label_by_key: dict[str, str] = {}
    for field in KEYBIND_FIELDS:
        value = normalize_key(raw_keys.get(field.key, field.default))
        if value in label_by_key:
            raise KeybindError(
                f"键位冲突：{label_by_key[value]} 和 {field.label} 都绑定到 {value}"
            )
        keys[field.key] = value
        label_by_key[value] = field.label

    raw_buffs = raw.get("buffs", None)
    if raw_buffs is None:
        raw_buffs = [
            {"name": buff.name, "key": buff.key, "interval": buff.interval}
            for buff in DEFAULT_BUFFS
        ]
    if not isinstance(raw_buffs, list):
        raise KeybindError("buffs 必须是列表")
    if len(raw_buffs) > MAX_BUFFS:
        raise KeybindError(f"最多只能配置 {MAX_BUFFS} 个 Buff")
    buffs: list[BuffBinding] = []
    for index, item in enumerate(raw_buffs, 1):
        buff = _parse_buff(item, index)
        if buff.key in label_by_key:
            raise KeybindError(
                f"键位冲突：{label_by_key[buff.key]} 和 Buff「{buff.name}」"
                f"都绑定到 {buff.key}"
            )
        label_by_key[buff.key] = f"Buff「{buff.name}」"
        buffs.append(buff)
    return KeyBindings(keys=keys, buffs=tuple(buffs))


def load_keybinds_file(path: str | os.PathLike) -> KeyBindings:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise KeybindError("键位文件不是有效 JSON") from exc
    except UnicodeError as exc:
        raise KeybindError("键位文件不是 UTF-8 文本") from exc
    if not isinstance(raw, Mapping):
        raise KeybindError("键位文件格式不正确")
    return validate_keybinds(raw)


def load_keybinds_or_default(
    path: str | os.PathLike | None,
    log: Any = None,
) -> tuple[KeyBindings, str]:
    """Load defaults when no file exists; keep the error text for display."""
    if path is None:
        return default_values(), ""
    try:
        return load_keybinds_file(path), ""
    except FileNotFoundError:
        return default_values(), ""
    except (OSError, KeybindError) as exc:
        if log is not None:
            try:
                log(f"keybind settings ignored; using defaults: {exc}")
            except Exception:
                pass
        return default_values(), str(exc)


def write_keybinds_file(path: str | os.PathLike,
                        values: Mapping[str, Any] | KeyBindings) -> KeyBindings:
    full = values if isinstance(values, KeyBindings) else validate_keybinds(values)
    payload = full.to_mapping()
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
    """Arguments that let a controller follow the panel's keybind file live."""
    return ["--keybinds", str(KEYBINDS_FILE)]


# Historical literal key names used by the legacy controller, mapped to the
# logical binding field.  New RL action specs use logical names directly.
_ALIAS_TO_FIELD = {
    "left": "left", "right": "right", "up": "up", "down": "down",
    "alt": "jump", "jump": "jump",
    "ctrl": "normal_attack", "attack": "normal_attack",
    "normal_attack": "normal_attack",
    "x": "strong_attack", "skill_x": "strong_attack",
    "strong_attack": "strong_attack",
    "c": "group_attack", "skill_c": "group_attack",
    "group_attack": "group_attack",
    "z": "pickup", "pickup": "pickup",
    "delete": "hp_potion", "hp_potion": "hp_potion",
    "insert": "mp_potion", "mp_potion": "mp_potion",
    "=": "sit", "sit": "sit",
}


class BindingIO:
    """Proxy around ``GameIO`` that resolves logical keys through bindings."""

    def __init__(self, game_io: Any, bindings: KeyBindings):
        self._io = game_io
        self.bindings = bindings

    @property
    def raw_io(self) -> Any:
        return self._io

    def set_bindings(self, bindings: KeyBindings) -> None:
        self.bindings = bindings

    def resolve_key(self, key: str) -> str:
        field = _ALIAS_TO_FIELD.get(key)
        if field is None:
            return key
        return self.bindings.keys[field]

    def key_down(self, key: str) -> None:
        self._io.key_down(self.resolve_key(key))

    def key_up(self, key: str) -> None:
        self._io.key_up(self.resolve_key(key))

    def tap(self, key: str, duration: float = 0.06, settle: float = 0.0) -> None:
        self._io.tap(self.resolve_key(key), duration, settle)

    def tap_many(self, keys: Iterable[str], gap: float = 0.04) -> None:
        for key in keys:
            self._io.tap(self.resolve_key(key), 0.05, gap)

    def raw_key_down(self, key: str) -> None:
        self._io.key_down(key)

    def raw_key_up(self, key: str) -> None:
        self._io.key_up(key)

    def raw_tap(self, key: str, duration: float = 0.06, settle: float = 0.0) -> None:
        self._io.tap(key, duration, settle)

    def release_all_keys(self) -> None:
        """Release every bound key, plus keys the base IO always releases."""
        keys = set(self.bindings.keys.values())
        keys.update(buff.key for buff in self.bindings.buffs)
        for key in sorted(keys):
            try:
                self._io.key_up(key)
            except Exception:
                pass
        release = getattr(self._io, "release_all_keys", None)
        if callable(release):
            try:
                release()
            except Exception:
                pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._io, name)


class BuffScheduler:
    """Independent per-buff due times; bindings can be replaced live."""

    def __init__(self, bindings: KeyBindings, now: float | None = None):
        now = time.time() if now is None else float(now)
        self._entries: list[tuple[BuffBinding, float]] = [
            (buff, 0.0) for buff in bindings.buffs
        ]
        self._now = now

    @property
    def entries(self) -> tuple[tuple[BuffBinding, float], ...]:
        return tuple(self._entries)

    def sync(self, bindings: KeyBindings, now: float | None = None) -> None:
        """Keep due times for unchanged buffs and add newly bound buffs."""
        now = time.time() if now is None else float(now)
        previous: dict[tuple[str, str, float], float] = {
            (buff.name, buff.key, buff.interval): due
            for buff, due in self._entries
        }
        entries: list[tuple[BuffBinding, float]] = []
        for buff in bindings.buffs:
            identity = (buff.name, buff.key, buff.interval)
            entries.append((buff, previous.get(identity, 0.0)))
        self._entries = entries
        self._now = now

    def due(self, now: float) -> tuple[BuffBinding, ...]:
        return tuple(buff for buff, due in self._entries if now >= due)

    def mark(self, buff: BuffBinding, now: float) -> None:
        """Record a fresh press for one buff, keeping its identity."""
        identity = (buff.name, buff.key, buff.interval)
        for index, (entry, _due) in enumerate(self._entries):
            if (entry.name, entry.key, entry.interval) == identity:
                self._entries[index] = (entry, float(now) + entry.interval)
                self._now = float(now)
                return
        # A stale binding is ignored; the next sync will add/replace it.
        self._now = float(now)
