"""Live controller for the MapleStory map 金银岛 / 堕落主义.

The bot is deliberately small and reactive:
  * one screenshot -> HUD + minimap + player + same-floor monsters
  * a compact policy (bot/policy.py) scores attack / approach / potion / sit
  * the selected action is sent as a short synthetic key tap

It runs under the elevated admin bridge so SendInput reaches the game.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
try:
    import winsound
except Exception:
    winsound = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.policy import Action, ActionModel
from bot import tuning
from bot.chat_assistant import ChatAssistant
from bot.capture_store import prune_captures
from bot.party_log import PartyAcceptLog
from bot.vision import Observation, Vision, find_player_dot, read_hud
from bot.winio import GameIO, control_panel_open
from bot.lie_handler import (
    LieDetectorRunner,
    PLAY_H,
    PLAY_W,
    minigame_box_visible,
    preload_lie_solver,
    success_dialog_click_point,
)

LOG_DIR = ROOT / "bot" / "logs"
CAPTURE_DIR = ROOT / "bot" / "captures"
CHAT_HISTORY_LOG = LOG_DIR / "chat_history.log"
PARTY_ACCEPT_LOG = LOG_DIR / "party_accepts.log"
STATUS_FILE = ROOT / "bot" / "live_status.json"
HISTORY_FILE = ROOT / "bot" / "live_history.csv"
STOP_FILE = ROOT / "bot" / "STOP"
FORCE_DRY_FILE = ROOT / "bot" / "FORCE_DRY"
FORCE_BLUE_DRY_FILE = ROOT / "bot" / "FORCE_BLUE_DRY"

GROUND_REGIONS = ("ground_left", "ground_middle", "ground_right", "pipe_right")
SAFE_REST_REGIONS = ("ground_left", "ground_middle", "ground_right")
DRY_REST_DESCENT_TIMEOUT = 20.0
DRY_REST_COOLDOWN = 30.0
DEFENSE_BUFF_KEY = "1"
LOOT_SWEEP_BURST = 12
LOOT_SWEEP_AIR_BURST = 6
LOOT_SWEEP_FINISH_BURST = 8
GROUND_ROPE_X = 109.0
GROUND_ROPE_TOL = 0.70
PLATFORM_SWEEP_BOUNDS = {
    # Minimap x at the actual platform ends (with a small safety margin).
    "second": (64.0, 145.0),
    "third": (42.0, 145.0),
}
PLATFORM_SWEEP_BARRIER_Y = {"second": 145.0, "third": 171.5}
PLATFORM_SWEEP_FALL_Y = {"second": 160.0, "third": 185.0}
PLATFORM_SWEEP_LEG_TIMEOUT = 30.0

LOG_DIR.mkdir(parents=True, exist_ok=True)
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)


class LieDetectorDetected(RuntimeError):
    """Raised when the game shows a human-verification popup."""


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def classify_hunting_floor(dot_y: float) -> str | None:
    if 145.0 <= dot_y <= 155.0:
        return "second"
    if 167.5 <= dot_y <= 179.5:
        return "third"
    return None


def classify_region(dot) -> str | None:
    x, dot_y = dot
    if 145.0 <= dot_y <= 155.0:
        return "second"
    if 167.5 <= dot_y <= 179.5:
        return "third"
    if 184.0 <= dot_y <= 191.5:
        return "ground_left"
    if 191.5 < dot_y <= 197.8:
        # The grey pipe and debris on the right side of the map also have
        # footholds at about the middle-step height.  They are not the
        # ground-middle step and must be walked off to the left.
        if x > 110.5:
            return "pipe_right"
        return "ground_middle"
    if 197.8 < dot_y <= 204.5:
        return "ground_right"
    if 120.0 <= dot_y <= 132.0:
        return "top"
    if 140.5 <= dot_y < 145.0:
        return "aframe"
    return None


def ground_rope_tap(x: float) -> tuple[str, float] | None:
    """Return a short correction tap that centers the character on the ground rope.

    All successful grabs in the collected run history land at minimap x=109.0.
    The previous approach stopped at x>=106.2 and then jumped in place forever
    when the sampled x hovered around 107.54.  Use a small, proportional tap
    until the character is within the rope's grab tolerance.
    """
    dx = GROUND_ROPE_X - x
    if abs(dx) <= GROUND_ROPE_TOL:
        return None
    direction = "right" if dx > 0 else "left"
    duration = min(0.08, max(0.02, abs(dx) * 0.03))
    return direction, duration


def platform_sweep_bounds(region: str, coverage_percent: float) -> tuple[float, float] | None:
    """Return the centered scan span for a platform.

    ``coverage_percent`` is the portion of the platform width to visit.  The
    remainder is split evenly as a safety margin at both ends, keeping the
    character away from the edges where knockback can drop it.
    """
    base = PLATFORM_SWEEP_BOUNDS.get(region)
    if base is None:
        return None
    left, right = base
    coverage = max(0.0, min(100.0, float(coverage_percent))) / 100.0
    center = (left + right) / 2.0
    half = (right - left) * coverage / 2.0
    return center - half, center + half


class LiveBot:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        nameplate_path = Path(args.nameplate)
        popup_path = Path(args.lie_popup_template)
        if not nameplate_path.is_file():
            raise FileNotFoundError(
                f"nameplate template not found: {nameplate_path}. "
                "Create it with tools/capture_nameplate.py (see README.md)."
            )
        if not popup_path.is_file():
            raise FileNotFoundError(
                f"lie-detector popup template not found: {popup_path}. "
                "Restore the shipped template or pass --lie-popup-template."
            )
        self.io = GameIO()
        self.v = Vision(str(nameplate_path), popup_template=str(popup_path))
        if self.v.nameplate is None:
            raise FileNotFoundError(f"could not read nameplate template: {nameplate_path}")
        if self.v.popup_template is None:
            raise FileNotFoundError(
                f"could not read lie-detector popup template: {popup_path}"
            )
        self.model = ActionModel()
        self.model.hp_potion_threshold = args.hp_potion
        self.model.hp_rest_threshold = args.hp_rest
        self.model.hp_resume_threshold = args.hp_resume
        self.model.attack_range = args.attack_range
        self.model.desired_range = args.desired_range
        self.model.safe_rest_gap = args.safe_rest_gap
        self.model.mp_potion_threshold = args.mp_potion
        self.model.mp_skill_x_min = args.skill_x_min_mp
        self.model.mp_skill_c_min = args.skill_c_min_mp
        self.model.mp_skill_x_min_dry = args.skill_x_min_mp_dry
        self.model.mp_skill_c_min_dry = args.skill_c_min_mp_dry
        self.model.group_min_targets = args.group_min
        self.defense_buff_interval = float(args.defense_buff_interval)
        self.hp_probe_interval = float(args.hp_probe_interval)
        self.loot_sweep_interval = float(args.loot_sweep_interval)
        self.loot_sweep_coverage = int(getattr(args, "loot_sweep_coverage", 80))
        self.capture_interval = float(getattr(args, "capture_interval", 0.0))
        self.capture_limit_mb = int(getattr(args, "capture_limit_mb", 256))
        settings_path = getattr(args, "settings", None)
        self.settings_path = (
            Path(settings_path).expanduser().resolve() if settings_path else None
        )
        self._tuning_mtime_ns = None
        self._tuning_error = ""

        self.sitting = False
        self.facing = 1
        self.potions_exhausted = False
        self.potion_failures = 0
        self.potions_used = 0
        self.attacks = 0
        self.sit_since = 0.0
        self.sit_start_hp = 100
        self.last_hp = 100
        self.last_exp = -1.0
        self.floor = "third"
        self.floor_unknown_since = None
        self.level_ups = 0
        self.stop_reason = ""
        self.start_time = time.time()
        self.last_status_write = 0.0
        self.last_history_write = 0.0
        self.last_capture = 0.0
        self.last_decision_key = None
        self.history_header_written = HISTORY_FILE.exists()
        self.iteration = 0
        self.last_obs: Observation | None = None
        self.last_decision: Action | None = None
        self.ctrl_down = False
        self.ctrl_started = 0.0
        self.last_attack_time = 0.0
        self.last_damage_time = 0.0
        self.skill_held = None
        self.skill_selected_at = 0.0
        self.blue_exhausted = False
        self.blue_failures = 0
        self.blue_used = 0
        self.skill_ready_at = 0.0
        self.skill_cooldown = args.skill_cooldown
        self.skill_casts = {"x": 0, "c": 0}
        self.floor_arrival_time = time.time()
        self.last_target_time = time.time()
        self.switch_retry_at = 0.0
        self.rng = random.Random()
        self.pickups = 0
        self.pickup_taps = 0
        self.next_pickup_at = 0.0
        self.next_hp_potion_at = 0.0
        self.next_blue_potion_at = 0.0
        self.dry_rest_mode = False
        self.dry_rest_since = 0.0
        self.dry_rest_cooldown_until = 0.0
        self.next_hp_probe_at = 0.0
        self.next_defense_buff_at = 0.0
        self.next_loot_sweep_at = 0.0
        self.breaks = 0
        self.mouse_fidgets = 0
        self.next_break_at = self.start_time + self.rng.uniform(180.0, 300.0)
        self.next_mouse_fidget_at = self.start_time + self.rng.uniform(20.0, 60.0)
        self.floor_dwell_target = args.floor_dwell
        self.empty_switch_target = args.empty_switch
        if self.settings_path:
            self.load_tuning()
        self.next_loot_sweep_at = time.time() + self.loot_sweep_interval
        self.next_capture_at = (
            time.time() + self.capture_interval if self.capture_interval > 0 else 0.0
        )
        self.chat = ChatAssistant(
            getattr(args, "chat_settings", None),
            args.nameplate,
            self.log,
            chat_log_path=CHAT_HISTORY_LOG,
        )
        self.party_accept_log = PartyAcceptLog(PARTY_ACCEPT_LOG)
        if args.auto_solve_lie:
            preload_lie_solver(self.log)

    # ---------------------------------------------------------------- helpers
    def log(self, text: str) -> None:
        print(f"{stamp()} {text}", flush=True)

    def jitter(self, value: float, spread: float = 0.2, lo: float = 0.0) -> float:
        """Humanize a timing value; disable with --no-humanize."""
        if not self.args.humanize:
            return value
        return max(lo, value * self.rng.uniform(1.0 - spread, 1.0 + spread))

    def requested_stop(self) -> bool:
        if STOP_FILE.exists():
            self.stop_reason = "STOP file"
            return True
        if self.io.ensure_stop_keys():
            self.stop_reason = "F9"
            return True
        if self.args.seconds and time.time() - self.start_time >= self.args.seconds:
            self.stop_reason = "duration reached"
            return True
        return False

    def potions_are_dry(self) -> bool:
        return bool(self.potions_exhausted or self.args.dry or FORCE_DRY_FILE.exists())

    def blue_potions_are_dry(self) -> bool:
        return bool(self.blue_exhausted or self.args.blue_dry or FORCE_BLUE_DRY_FILE.exists())

    def hp_probe_due(self, obs: Observation, now: float) -> bool:
        """True when the bot should test for manually refilled HP potions."""
        if not (self.dry_rest_mode and self.sitting and self.potions_exhausted):
            return False
        if self.args.dry or FORCE_DRY_FILE.exists():
            return False
        if now < self.next_hp_probe_at:
            return False
        return obs.hp < self.model.hp_resume_threshold

    def defense_buff_due(self, now: float, player_visible: bool = True) -> bool:
        """True when the defense-buff hotkey should be refreshed."""
        return (player_visible and not self.dry_rest_mode and
                not self.sitting and now >= self.next_defense_buff_at)

    def loot_sweep_due(self, now: float, *, player_visible: bool, region: str | None,
                       hp: float) -> bool:
        """True when it is time for the periodic pickup pulse."""
        if not self.args.auto_pickup or not player_visible:
            return False
        if self.dry_rest_mode or self.sitting or now < self.next_loot_sweep_at:
            return False
        if hp <= self.model.hp_potion_threshold:
            return False
        return region in ("second", "third") + GROUND_REGIONS

    def apply_tuning(self, values: dict[str, int | float]) -> None:
        """Apply a validated tuning mapping to the live model and timers."""
        old_floor_dwell = float(self.args.floor_dwell)
        old_empty_switch = float(self.args.empty_switch)
        old_capture_interval = float(getattr(self, "capture_interval", 0.0))
        old_capture_limit = int(getattr(self, "capture_limit_mb",
                                        int(values["capture_limit_mb"])))
        self.model.hp_potion_threshold = int(values["hp_potion"])
        self.model.mp_potion_threshold = int(values["mp_potion"])
        self.defense_buff_interval = float(values["defense_buff_interval"])
        self.hp_probe_interval = float(values["hp_probe_interval"])
        self.loot_sweep_interval = float(values["loot_sweep_interval"])
        self.args.hp_potion = int(values["hp_potion"])
        self.args.mp_potion = int(values["mp_potion"])
        self.args.defense_buff_interval = self.defense_buff_interval
        self.args.hp_probe_interval = self.hp_probe_interval
        self.args.loot_sweep_interval = self.loot_sweep_interval
        self.args.floor_dwell = float(values["floor_dwell"])
        self.args.empty_switch = float(values["empty_switch"])
        self.args.pickup_interval = float(values["pickup_interval"])
        self.capture_interval = float(values["capture_interval"])
        self.capture_limit_mb = int(values["capture_limit_mb"])
        self.args.capture_interval = self.capture_interval
        self.args.capture_limit_mb = self.capture_limit_mb
        self.loot_sweep_coverage = int(values["loot_sweep_coverage"])
        self.args.loot_sweep_coverage = self.loot_sweep_coverage
        now = time.time()
        if self.next_defense_buff_at:
            self.next_defense_buff_at = min(
                self.next_defense_buff_at, now + self.defense_buff_interval)
        if self.next_hp_probe_at:
            self.next_hp_probe_at = min(
                self.next_hp_probe_at, now + self.hp_probe_interval)
        if self.next_loot_sweep_at:
            self.next_loot_sweep_at = min(
                self.next_loot_sweep_at, now + self.loot_sweep_interval)
        if self.capture_interval <= 0:
            self.next_capture_at = 0.0
        elif self.capture_interval != old_capture_interval or not getattr(self, "next_capture_at", 0.0):
            self.next_capture_at = now + self.capture_interval
        if self.capture_limit_mb != old_capture_limit:
            try:
                self.prune_capture_storage()
            except Exception:
                pass
        if self.args.floor_dwell != old_floor_dwell:
            self.floor_dwell_target = self.sample_floor_dwell()
        if self.args.empty_switch != old_empty_switch:
            self.empty_switch_target = self.sample_empty_switch()

    def load_tuning(self) -> None:
        """Reload the tuning file when its modification time changes."""
        if not self.settings_path:
            return
        try:
            stamp = self.settings_path.stat().st_mtime_ns
        except OSError:
            return
        if stamp == self._tuning_mtime_ns:
            return
        self._tuning_mtime_ns = stamp
        try:
            values = tuning.load_tuning_file(self.settings_path)
        except (OSError, tuning.TuningError) as exc:
            message = str(exc)
            if message != self._tuning_error:
                self._tuning_error = message
                self.log(f"tuning settings ignored: {message}")
            return
        self._tuning_error = ""
        self.apply_tuning(values)
        self.log("tuning applied: " + ", ".join(
            f"{field.key}={values[field.key]}" for field in tuning.TUNING_FIELDS
        ))

    def write_status(self, obs: Observation, action: Action | None, same: list[dict],
                     shot: str = "", now: float | None = None) -> None:
        now = now or time.time()
        payload = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "running_for": round(now - self.start_time, 1),
            "state": action.kind if action else "starting",
            "reason": action.reason if action else "",
            "scores": action.candidates[:4] if action else [],
            "floor": self.floor,
            "dot": [round(obs.dot[0], 2), round(obs.dot[1], 2)],
            "player": list(obs.player) if obs.player else None,
            "hp": obs.hp, "mp": obs.mp, "exp": round(obs.exp, 2),
            "same_floor_targets": len(same),
            "nearest_target": ({
                "kind": same[0]["kind"], "x": round(same[0]["x"], 1),
                "dx": round(same[0]["dist"], 1), "top": same[0]["top"],
            } if same else None),
            "all_monsters": len(obs.monsters),
            "sitting": self.sitting,
            "facing": self.facing,
            "potions_exhausted": self.potions_are_dry(),
            "potions_used": self.potions_used,
            "blue_potions_exhausted": self.blue_potions_are_dry(),
            "blue_potions_used": self.blue_used,
            "blue_potion_failures": self.blue_failures,
            "next_hp_potion_in": round(max(0.0, self.next_hp_potion_at - now), 2),
            "next_mp_potion_in": round(max(0.0, self.next_blue_potion_at - now), 2),
            "skill_casts": dict(self.skill_casts),
            "skill_held": self.skill_held,
            "hold_skills": bool(self.args.hold_skills),
            "skill_ready_in": round(max(0.0, self.skill_ready_at - now), 2),
            "skill_hold_age": round(now - self.skill_selected_at, 2) if self.skill_held else 0.0,
            "pickup_attempts": self.pickups,
            "pickup_taps": self.pickup_taps,
            "auto_pickup": bool(self.args.auto_pickup),
            "humanize": bool(self.args.humanize),
            "human_breaks": self.breaks,
            "mouse_fidgets": self.mouse_fidgets,
            "floor_dwell": round(now - self.floor_arrival_time, 1),
            "floor_dwell_target": round(self.floor_dwell_target, 1),
            "since_last_target": round(now - self.last_target_time, 1),
            "switch_retry_in": round(max(0.0, self.switch_retry_at - now), 1),
            "attacks": self.attacks,
            "level_ups": self.level_ups,
            "screenshot": shot,
            "stop_reason": self.stop_reason,
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp = STATUS_FILE.with_suffix(".json.tmp")
        status_ok = False
        for attempt in range(3):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, STATUS_FILE)
                status_ok = True
                break
            except OSError:
                # A reader (for example PowerShell Get-Content) can hold the
                # destination open and make MoveFileEx return access denied.
                # A transient lock must never kill the hunt.
                if attempt == 2:
                    try:
                        STATUS_FILE.write_text(text, encoding="utf-8")
                        status_ok = True
                    except OSError:
                        pass
                time.sleep(0.03)
        if not status_ok and not getattr(self, "_status_write_warned", False):
            self._status_write_warned = True
            self.log("warning: could not update live_status.json (file locked?)")
        if now - self.last_history_write >= 4.0:
            try:
                with HISTORY_FILE.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    if not self.history_header_written:
                        writer.writerow(["time", "seconds", "floor", "hp", "mp", "exp", "dot_x", "dot_y",
                                         "state", "reasons", "targets", "potions_used", "attacks",
                                         "sitting", "dry"])
                        self.history_header_written = True
                    writer.writerow([payload["time"], payload["running_for"], self.floor, obs.hp, obs.mp,
                                     round(obs.exp, 2), round(obs.dot[0], 2), round(obs.dot[1], 2),
                                     payload["state"], payload["reason"], len(same), self.potions_used,
                                     self.attacks, self.sitting, self.potions_are_dry()])
                self.last_history_write = now
            except OSError:
                if not getattr(self, "_history_write_warned", False):
                    self._history_write_warned = True
                    self.log("warning: could not append live_history.csv (file locked?)")

    def save_capture(self, img, name: str) -> str:
        path = CAPTURE_DIR / name
        img.save(path)
        self.prune_capture_storage()
        return str(path)

    def prune_capture_storage(self) -> None:
        """Enforce the configured screenshot size cap by deleting oldest images."""
        try:
            limit_mb = max(0, int(self.capture_limit_mb))
            result = prune_captures(CAPTURE_DIR, limit_mb * 1024 * 1024)
        except Exception as exc:
            self.log(f"capture storage limit check failed: {type(exc).__name__}: {exc}")
            return
        if result.deleted:
            self.log(
                f"capture storage limit {limit_mb} MB: deleted {result.deleted} oldest "
                f"image(s), freed {result.freed_bytes / (1024 * 1024):.1f} MB, "
                f"kept {result.kept}"
            )

    def capture_checked(self):
        focus_lost_logged = False
        while True:
            if not self.io.is_foreground():
                # Do not keep attack keys held while another window owns the
                # foreground, and do not send any more keys until the game is
                # back.  Quick-settings flyouts are dismissed by focus().
                self.release_ctrl()
                if not focus_lost_logged:
                    if control_panel_open():
                        self.log("game foreground lost; control panel is open; waiting for operator")
                    else:
                        self.log("game foreground lost; pausing input until restored")
                    focus_lost_logged = True
                # The panel holds a named mutex while it is open.  Never fight
                # the operator for the foreground in that case; the panel's
                # "return to game" button or closing it restores normal focus
                # recovery.
                if not control_panel_open():
                    self.io.focus(settle=0.03)
                if not self.io.is_foreground():
                    time.sleep(0.15)
                    continue
                self.log("game foreground restored")
                focus_lost_logged = False
            img = self.io.capture(focus=False)
            # Check again after the grab: focus can change during capture.
            if self.io.is_foreground():
                break
        if self.v.is_lie_detector(img):
            shot = self.save_capture(img, f"lie_detector_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            self.stop_reason = "lie detector"
            if self.args.auto_solve_lie:
                self.log(f"LIE DETECTOR DETECTED - handing to auto-solver ({shot})")
            else:
                self.log(f"LIE DETECTOR DETECTED - stopping automation ({shot})")
            if winsound is not None:
                try:
                    winsound.MessageBeep(winsound.MB_ICONHAND)
                except Exception:
                    pass
            raise LieDetectorDetected("lie detector popup on screen")
        return img

    def observe(self):
        img = self.capture_checked()
        obs = self.v.observe(img, with_monsters=True)
        return img, obs

    def observe_hud(self):
        """Capture once and read only the HUD gauges (for potion confirmation)."""
        img = self.capture_checked()
        hp, mp, exp = read_hud(np.asarray(img))
        return img, hp, mp, exp

    def stand_up(self, direction: int | None = None) -> None:
        """Stand without toggling sit again; a movement key never sits down."""
        self.release_ctrl()
        if direction is None:
            direction = -1 if self.last_obs and self.last_obs.dot[0] > 100 else 1
        key = "left" if direction < 0 else "right"
        self.io.tap(key, 0.045, 0.08)
        self.facing = direction
        self.sitting = False

    def release_ctrl_only(self) -> None:
        if self.ctrl_down:
            try:
                self.io.key_up("ctrl")
            finally:
                self.ctrl_down = False
                self.last_attack_time = time.time()

    def release_skill(self) -> None:
        if self.skill_held:
            try:
                self.io.key_up(self.skill_held)
            finally:
                self.skill_held = None
                self.last_attack_time = time.time()

    def release_ctrl(self) -> None:
        """Release all held attack keys (Ctrl and any held X/C)."""
        self.release_ctrl_only()
        self.release_skill()

    def hold_ctrl(self) -> None:
        if self.skill_held:
            self.release_skill()
        if not self.ctrl_down:
            self.io.key_down("ctrl")
            self.ctrl_down = True
            self.ctrl_started = time.time()
            self.last_attack_time = self.ctrl_started
            self.attacks += 1

    def hold_skill(self, key: str) -> None:
        """Hold X/C so the client auto-repeats the skill at attack speed."""
        if self.skill_held == key:
            return
        self.release_ctrl_only()
        self.release_skill()
        self.io.key_down(key)
        self.skill_held = key
        self.skill_selected_at = time.time()
        self.skill_casts[key] += 1
        self.attacks += 1
        self.last_attack_time = time.time()

    # ------------------------------------------------------------- recovery
    def read_dot(self):
        return find_player_dot(self.capture_checked())

    def read_state(self):
        """Capture once and return image, minimap dot, HP%, MP%."""
        img = self.capture_checked()
        arr = np.asarray(img)
        dot = find_player_dot(arr)
        hp, mp, _ = read_hud(arr)
        return img, dot, hp, mp

    def travel_heal_if_needed(self, hp: int, mp: int, dot) -> bool:
        if hp <= self.model.hp_potion_threshold and not self.potions_are_dry():
            self.release_ctrl()
            light = Observation(dot=dot, hp=hp, mp=mp, exp=0.0)
            self.execute(Action("drink_hp"), light, time.time())
            return True
        return False

    def travel_safe_enough(self, hp: int) -> bool:
        if hp <= 25:
            return False
        if self.potions_are_dry() and hp <= self.model.hp_rest_threshold:
            return False
        return True

    def sample_floor_dwell(self) -> float:
        if self.args.floor_dwell <= 0:
            return 0.0
        if not self.args.humanize:
            return self.args.floor_dwell
        return max(4.0, self.args.floor_dwell * self.rng.uniform(0.75, 1.25))

    def sample_empty_switch(self) -> float:
        if self.args.empty_switch <= 0:
            return 0.0
        if not self.args.humanize:
            return self.args.empty_switch
        return max(1.5, self.args.empty_switch * self.rng.uniform(0.8, 1.3))

    def loot_opportunity(self, obs: Observation, action: Action, same: list[dict],
                         now: float) -> bool:
        """Decide whether to spend a short beat picking up nearby drops.

        We do not yet OCR the individual icons.  Pressing Z near a dropped item
        picks it up; it is best done while moving/patrolling with no monster in
        immediate reach, which is exactly when the policy would otherwise be
        taking an approach or patrol step.
        """
        if not self.args.auto_pickup or now < self.next_pickup_at:
            return False
        if self.sitting or action.kind not in ("approach", "patrol"):
            return False
        if obs.player is None or obs.hp < 35:
            return False
        if any(m["dist"] <= self.model.attack_range + 80.0 for m in same):
            return False
        return True

    def maybe_micro_break(self, obs: Observation, same: list[dict], now: float) -> bool:
        """Insert an occasional short, safe human-style pause.

        This is a best-effort anti-detection measure; it does not change the
        game rules or guarantee that the anti-bot system will not fire.
        """
        if not self.args.humanize or now < self.next_break_at:
            return False
        if obs.player is None or self.sitting or obs.hp < 50:
            return False
        if any(m["dist"] < 270.0 for m in same):
            return False
        self.release_ctrl()
        pause = self.rng.uniform(0.7, 1.8)
        self.breaks += 1
        self.log(f"human break: pausing {pause:.2f}s (no monster within 270px)")
        time.sleep(pause)
        self.next_break_at = time.time() + self.rng.uniform(180.0, 420.0)
        return True

    def maybe_mouse_fidget(self, obs: Observation, now: float) -> bool:
        """Move the pointer occasionally like a person idly using the mouse.

        This only uses SetCursorPos (never a click).  It is a small,
        best-effort humanisation measure and is not a guaranteed anti-cheat
        bypass.
        """
        if not self.args.humanize or now < self.next_mouse_fidget_at:
            return False
        if obs.player is None:
            return False
        try:
            self.io.update_rect()
            ox, oy, cw, ch = self.io.client
            if cw <= 0 or ch <= 0:
                return False
            x = ox + int(cw * self.rng.uniform(0.25, 0.75))
            y = oy + int(ch * self.rng.uniform(0.30, 0.70))
            self.io.move_cursor(x, y)
            self.mouse_fidgets += 1
            self.next_mouse_fidget_at = now + self.rng.uniform(25.0, 75.0)
            return True
        except Exception:
            self.next_mouse_fidget_at = now + self.rng.uniform(25.0, 75.0)
            return False

    def reset_after_lie_detector(self) -> None:
        """Clear transient combat state before resuming after a solved check."""
        self.release_ctrl()
        self.stop_reason = ""
        self.sitting = False
        self.dry_rest_mode = False
        self.dry_rest_since = 0.0
        self.dry_rest_cooldown_until = 0.0
        self.last_obs = None
        self.last_decision = None
        self.last_decision_key = None
        self.skill_ready_at = 0.0
        self.skill_selected_at = 0.0
        self.last_damage_time = 0.0
        self.last_attack_time = 0.0
        self.floor_arrival_time = time.time()
        self.last_target_time = time.time()
        self.switch_retry_at = time.time() + 2.0
        self.next_pickup_at = 0.0
        self.next_hp_potion_at = 0.0
        self.next_blue_potion_at = 0.0
        # The warning can interrupt while the character is sitting on a chair;
        # a short movement tap stands the character without affecting combat.
        try:
            self.io.focus(settle=0.05)
            img = self.io.capture()
            if not self.v.is_lie_detector(img):
                arr = np.asarray(img)
                try:
                    d = find_player_dot(arr)
                    direction = -1 if d[0] > 100 else 1
                except Exception:
                    direction = 1
                self.io.tap("left" if direction < 0 else "right", 0.04, 0.05)
                self.facing = direction
        except Exception:
            pass

    def walk_to_x_safe(self, target_x: float, timeout: float = 6.0,
                       tol: float = 1.5, floor_band=None) -> bool:
        self.release_ctrl()
        t0 = time.time()
        held = None
        try:
            while time.time() - t0 < timeout:
                img, dot, hp, mp = self.read_state()
                if floor_band is not None and not (floor_band[0] <= dot[1] <= floor_band[1]):
                    return False
                if hp <= self.model.hp_potion_threshold and not self.potions_are_dry():
                    if held:
                        self.io.key_up(held)
                        held = None
                    light = Observation(dot=dot, hp=hp, mp=mp, exp=0.0)
                    self.execute(Action("drink_hp"), light, time.time())
                    continue
                if not self.travel_safe_enough(hp):
                    return False
                diff = target_x - dot[0]
                if abs(diff) <= tol:
                    return True
                direction = "right" if diff > 0 else "left"
                if held != direction:
                    if held:
                        self.io.key_up(held)
                    self.io.key_down(direction)
                    held = direction
                time.sleep(0.09)
            return False
        finally:
            if held:
                try:
                    self.io.key_up(held)
                except Exception:
                    pass

    def ensure_safe_center(self, dot) -> bool:
        if 145.0 <= dot[1] <= 155.5:
            band = (145.0, 155.5)
        elif 171.5 <= dot[1] <= 180.5:
            band = (171.5, 180.5)
        else:
            return False
        if 66.0 <= dot[0] <= 132.0:
            return False
        # Move just inside the safe edge instead of all the way to the middle.
        # This cuts ~4-5 s per arrival while still keeping us away from the
        # knock-off zone.
        target_x = 72.0 if dot[0] < 66.0 else 126.0
        self.log(f"travel: centering from x={dot[0]:.2f} at y={dot[1]:.2f} "
                 f"toward {target_x:.0f}")
        return self.walk_to_x_safe(target_x, timeout=6.0, tol=2.0, floor_band=band)

    def _leave_third_aframe(self):
        for _ in range(20):
            img, dot, hp, mp = self.read_state()
            if dot[1] >= 171.5 or dot[1] > 181.0:
                return
            self.io.tap("right", 0.06, 0.12)

    def climb_third_to_second(self) -> bool:
        """Use the right-hand A-frame below R2 to climb from third to second."""
        self.release_ctrl()
        self.log("travel: climbing third -> second via R2")
        t0 = time.time()
        ok = False
        looted_aframe = False
        try:
            while time.time() - t0 < 45.0:
                img, dot, hp, mp = self.read_state()
                x, y = dot
                if self.travel_heal_if_needed(hp, mp, dot):
                    continue
                if not self.travel_safe_enough(hp):
                    self.log("travel: HP low while climbing; aborting")
                    break
                if 145.0 <= y <= 156.0:
                    self.log("travel: reached second floor")
                    ok = True
                    break
                if 164.5 <= y < 171.5:
                    if not looted_aframe:
                        self.tap_pickup(6)
                        self.pickups += 1
                        looted_aframe = True
                    if x > 120.0:
                        if x < 133.8:
                            # Walk right on the A-frame, without holding Up,
                            # until we are under the R2 rope.
                            self.io.tap("right", 0.022, 0.10)
                            continue
                        # Same working recipe as the ground rope: jump while
                        # holding Up, then keep holding Up to climb.
                        self.io.key_down("up")
                        try:
                            self.io.tap("alt", 0.08, 0.0)
                            t1 = time.time()
                            while time.time() - t1 < 5.0:
                                time.sleep(0.06)
                                img2, dot2, hp2, mp2 = self.read_state()
                                if dot2[1] <= 150.0:
                                    break
                        finally:
                            self.io.key_up("up")
                        continue
                    self.io.tap("right", 0.12, 0.12)
                    continue
                if 171.5 <= y <= 181.0:
                    if x < 129.0:
                        self.walk_to_x_safe(131.0, timeout=3.0, tol=2.0,
                                            floor_band=(171.5, 181.0))
                        continue
                    if x > 133.6:
                        self.walk_to_x_safe(131.0, timeout=2.0, tol=2.0,
                                            floor_band=(171.5, 181.0))
                        continue
                    # Straight jump onto the A-frame; do not hold Up yet.
                    self.io.tap("alt", 0.08, 0.0)
                    time.sleep(1.15)
                    img2, dot2, hp2, mp2 = self.read_state()
                    self.log(f"travel: jump to A-frame -> {tuple(round(v, 2) for v in dot2)}")
                    continue
                if y > 181.0:
                    self.log("travel: fell below the third floor while climbing")
                    break
                time.sleep(0.08)
        finally:
            try:
                img, dot, hp, mp = self.read_state()
                if 164.5 <= dot[1] < 171.5:
                    self._leave_third_aframe()
            except Exception:
                pass
        if ok:
            return True
        self.log("travel: R2 climb failed")
        return False

    def drop_through_platform(self) -> None:
        """Hold Down and tap Alt to drop through the platform underfoot."""
        self.release_ctrl()
        self.io.key_down("down")
        try:
            time.sleep(0.05)
            self.io.tap("alt", 0.08, 0.0)
            time.sleep(0.45)
        finally:
            self.io.key_up("down")

    def drop_second_to_third(self) -> bool:
        """Drop directly from the second floor to the third with Down+Alt."""
        self.release_ctrl()
        self.log("travel: dropping second -> third with Down+Alt")
        t0 = time.time()
        while time.time() - t0 < 10.0:
            d, _stable = self.stable_dot(stable_for=0.25, timeout=1.5)
            y = d[1]
            if 171.5 <= y <= 185.0:
                self.log("travel: reached third floor")
                return True
            if y > 185.0:
                self.log("travel: landed below the third floor")
                break
            if y < 145.0:
                self.log(f"travel: dropped at unexpected height {tuple(round(v, 2) for v in d)}")
                break
            # On the second floor or caught on the A-frame: drop again.
            self.drop_through_platform()
            time.sleep(0.25)
        try:
            if 164.5 <= self.read_dot()[1] < 171.5:
                self._leave_third_aframe()
        except LieDetectorDetected:
            raise
        except Exception:
            pass
        self.log("travel: second->third descent failed")
        return False

    def stable_dot(self, stable_for: float = 0.40, timeout: float = 1.8):
        """Wait through any jump/fall arc and return a grounded minimap reading."""
        start = time.time()
        d = self.read_dot()
        last_change = start
        while time.time() - start < timeout:
            time.sleep(0.08)
            nd = self.read_dot()
            if abs(nd[1] - d[1]) > 0.30 or abs(nd[0] - d[0]) > 0.30:
                last_change = time.time()
            d = nd
            if time.time() - last_change >= stable_for:
                return d, True
        return d, False

    def climb_while_holding_up(self, target_y: float = 175.8, timeout: float = 4.0):
        """Hold Up (already pressed by caller) until the rope climb reaches target."""
        t0 = time.time()
        d = self.read_dot()
        try:
            while time.time() - t0 < timeout:
                time.sleep(0.05)
                d = self.read_dot()
                if d[1] <= target_y:
                    break
        finally:
            self.io.key_up("up")
        return d

    def recover_from_ground(self) -> bool:
        """Bring the character from any of the three ground steps back to the third floor."""
        self.release_ctrl()
        self.log("recovery: navigating from ground back to third floor")
        for attempt in range(40):
            # Let any jump apex finish first; a momentary mid-air height must
            # never be mistaken for the ground-middle step.
            d, stable = self.stable_dot()
            y = d[1]
            if 166.5 <= y <= 180.5:
                time.sleep(0.5)
                self.sitting = False
                self.log(f"recovery complete at {tuple(round(v, 2) for v in d)}")
                return True
            if not (184.0 <= y <= 204.5):
                time.sleep(0.2)
                continue
            if 184.0 <= y <= 191.5:
                # Ground-left: walk right off the first step onto ground-middle.
                self.log(f"recovery[{attempt}]: ground-left at {tuple(round(v, 2) for v in d)}; walking right")
                self.io.key_down("right")
                t0 = time.time()
                try:
                    while time.time() - t0 < 8.0:
                        time.sleep(0.05)
                        d = self.read_dot()
                        if 191.5 < d[1] < 198.0:
                            break
                finally:
                    self.io.key_up("right")
                time.sleep(0.4)
                self.sitting = False
                continue
            if 197.8 < y <= 204.5:
                # Ground-right: walk left until the step blocks us, then jump
                # left while still holding Left to climb onto ground-middle.
                self.log(f"recovery[{attempt}]: ground-right at {tuple(round(v, 2) for v in d)}; walking to step and hopping")
                self.io.key_down("left")
                t0 = time.time()
                last_x = self.read_dot()[0]
                still_since = time.time()
                try:
                    while time.time() - t0 < 7.0:
                        time.sleep(0.06)
                        dd = self.read_dot()
                        if dd[1] < 198.0:
                            break
                        if abs(dd[0] - last_x) < 0.15:
                            if time.time() - still_since > 0.30:
                                break
                        else:
                            last_x = dd[0]
                            still_since = time.time()
                    # Jump left while Left is still held.
                    self.io.tap("alt", 0.08, 0.0)
                    time.sleep(0.50)
                finally:
                    self.io.key_up("left")
                time.sleep(0.4)
                self.sitting = False
                continue
            if 191.5 < y <= 197.8:
                if d[0] > 110.5:
                    # Foothold on top of the grey pipe / debris above the
                    # right-hand ground.  Walk off its left end and fall to
                    # the real ground-right before following the normal route.
                    self.log(f"recovery[{attempt}]: on right-side pipe/ledge at {tuple(round(v, 2) for v in d)}; walking left off it")
                    self.io.key_down("left")
                    t0 = time.time()
                    try:
                        while time.time() - t0 < 4.0:
                            time.sleep(0.05)
                            d = self.read_dot()
                            if d[1] > 197.8 or d[0] < 109.5:
                                break
                    finally:
                        self.io.key_up("left")
                    time.sleep(0.4)
                    self.sitting = False
                    continue
                # Ground-middle: approach the rope at the right edge, then jump+Up.
                if d[0] < GROUND_ROPE_X - 3.5:
                    self.log(f"recovery[{attempt}]: ground-middle x={d[0]:.2f}; approaching rope")
                    self.io.key_down("right")
                    t0 = time.time()
                    try:
                        while time.time() - t0 < 4.0:
                            time.sleep(0.04)
                            d = self.read_dot()
                            if d[0] >= GROUND_ROPE_X - 3.5 or d[1] > 197.8:
                                break
                    finally:
                        self.io.key_up("right")
                    time.sleep(0.25)
                    self.sitting = False
                    continue
                adjustment = ground_rope_tap(d[0])
                if adjustment is not None:
                    direction, duration = adjustment
                    self.log(f"recovery[{attempt}]: ground-middle x={d[0]:.2f}; "
                             f"aligning to rope at x={GROUND_ROPE_X:.1f}")
                    self.io.tap(direction, duration, 0.12)
                    time.sleep(0.18)
                    self.sitting = False
                    continue
                self.log(f"recovery[{attempt}]: at rope x={d[0]:.2f}, jump+Up")
                self.io.key_down("up")
                try:
                    time.sleep(0.05)
                    self.io.tap("alt", 0.08, 0.0)
                    time.sleep(0.65)
                    d = self.read_dot()
                    if d[1] < 190.0:
                        # Could be a jump apex or a real grab. Give the rope a
                        # moment to carry the sprite well above the jump height.
                        time.sleep(0.85)
                        d2 = self.read_dot()
                        if d2[1] <= 180.0:
                            self.log(f"recovery[{attempt}]: grabbed rope at {tuple(round(v, 2) for v in d2)}")
                            self.climb_while_holding_up()
                            time.sleep(0.5)
                            if 166.5 <= self.read_dot()[1] <= 180.5:
                                self.sitting = False
                                return True
                            continue
                finally:
                    try:
                        self.io.key_up("up")
                    except Exception:
                        pass
                # No grab. Fall through to the next stable observation.
                self.sitting = False
                time.sleep(0.1)
                self.sitting = False
                # Nudge a hair toward the edge while we were already holding Up
                # but do not chase a moving target; the next loop re-evaluates X.
                continue
            # Transient mid-air or unsupported point: wait for the landing.
            time.sleep(0.25)
        self.log("recovery failed after multiple attempts")
        return False

    def drop_through_aframe(self) -> bool:
        self.io.key_down("down")
        try:
            self.io.tap("alt", 0.08, 0.15)
        finally:
            self.io.key_up("down")
        time.sleep(0.8)
        d = self.read_dot()
        return 145.0 <= d[1] <= 155.0

    def descend_from_top(self) -> bool:
        """Descend the top rope (x~94 on the minimap) and the A-frame onto the second floor."""
        self.release_ctrl()
        self.log("recovery: on top platform, descending to second floor")
        looted_aframe = False
        for attempt in range(16):
            d = self.read_dot()
            y = d[1]
            if 145.0 <= y <= 155.0:
                self.sitting = False
                self.log(f"recovery complete on second floor at {tuple(round(v, 2) for v in d)}")
                return True
            if 166.5 <= y <= 180.5:
                self.sitting = False
                return True
            if 140.5 <= y < 145.0:
                if not looted_aframe:
                    self.tap_pickup(6)
                    self.pickups += 1
                    looted_aframe = True
                self.log(f"recovery[{attempt}]: dropping through A-frame at {tuple(round(v, 2) for v in d)}")
                if self.drop_through_aframe():
                    self.sitting = False
                    return True
                continue
            if 120.0 <= y <= 132.0:
                if abs(94.0 - d[0]) > 0.75:
                    direction = "left" if d[0] > 94.0 else "right"
                    duration = min(0.14, max(0.035, abs(94.0 - d[0]) * 0.06))
                    self.io.tap(direction, duration, 0.15)
                    self.sitting = False
                    continue
                self.io.key_down("down")
                t0 = time.time()
                try:
                    while time.time() - t0 < 3.0:
                        time.sleep(0.05)
                        d = self.read_dot()
                        if d[1] >= 142.8:
                            break
                finally:
                    self.io.key_up("down")
                time.sleep(0.4)
                self.sitting = False
                continue
            time.sleep(0.25)
        self.log("top descent failed")
        return False

    def tap_pickup(self, taps: int) -> None:
        """Send a short series of Z taps and keep the pickup counters."""
        for _ in range(max(0, int(taps))):
            self.io.tap("z", self.jitter(0.045, 0.20, lo=0.03),
                        self.jitter(0.075, 0.30, lo=0.045))
            self.pickup_taps += 1

    def sweep_sample(self):
        """Non-blocking dot/HP sample used while the full loot sweep runs."""
        if not self.io.is_foreground():
            return None
        img = self.io.capture(focus=False)
        arr = np.asarray(img)
        if self.v.is_lie_detector(arr):
            self.log("loot sweep paused: lie detector popup detected")
            return None
        dot = find_player_dot(arr)
        hp, mp, _ = read_hud(arr)
        return dot, hp, mp

    def sweep_leg(self, target_x: float, direction: str, barrier_y: float,
                  fall_y: float) -> bool:
        """Walk one leg of a platform sweep, jumping and picking along the way."""
        t0 = time.time()
        next_z = 0.0
        next_jump = t0 + self.jitter(0.45, 0.35, lo=0.15)
        next_barrier_pick = 0.0
        last_jump_at = float("-inf")
        while time.time() - t0 < PLATFORM_SWEEP_LEG_TIMEOUT:
            sample = self.sweep_sample()
            if sample is None:
                return False
            dot, hp, mp = sample
            now = time.time()
            if self.requested_stop():
                return False
            if not self.io.is_foreground():
                return False
            if hp <= self.model.hp_potion_threshold and not self.potions_are_dry():
                light = Observation(dot=dot, hp=hp, mp=mp, exp=0.0)
                self.execute(Action("drink_hp"), light, now)
                continue
            if hp <= self.model.hp_potion_threshold:
                self.log(f"loot sweep interrupted: HP {hp} and potions dry")
                return False
            if dot[1] > fall_y:
                self.log(f"loot sweep interrupted: fell below {target_x:.1f} leg at dot={dot}")
                return False
            if (direction == "right" and dot[0] >= target_x) or (
                    direction == "left" and dot[0] <= target_x):
                self.tap_pickup(2)
                if not self.io.is_foreground():
                    return False
                self.io.tap("alt", self.jitter(0.08, 0.15, lo=0.05), 0.0)
                time.sleep(self.jitter(0.28, 0.2, lo=0.18))
                self.tap_pickup(3)
                return True
            if (dot[1] <= barrier_y and now - last_jump_at >= 0.85
                    and now >= next_barrier_pick):
                self.tap_pickup(3)
                next_barrier_pick = time.time() + 1.4
                continue
            if now >= next_z:
                self.tap_pickup(1)
                next_z = time.time() + self.jitter(0.24, 0.40, lo=0.14)
            if now >= next_jump:
                self.io.tap("alt", self.jitter(0.08, 0.15, lo=0.05), 0.0)
                last_jump_at = time.time()
                next_jump = time.time() + self.jitter(1.15, 0.22, lo=0.95)
            if not self.io.is_foreground():
                return False
            remaining = target_x - dot[0]
            duration = min(0.14, max(0.03, abs(remaining) * 0.035))
            self.io.tap(direction, self.jitter(duration, 0.18, lo=0.025), 0.0)
            time.sleep(0.02)
        return False

    def sweep_current_platform(self, region: str, start_dot) -> bool:
        """Clear the centered scan span of one platform, including barrier tops."""
        bounds = platform_sweep_bounds(
            region, getattr(self, "loot_sweep_coverage", 80))
        if bounds is None:
            return False
        left, right = bounds
        x = float(start_dot[0])
        if abs(x - left) <= abs(right - x):
            targets = (left, right)
        else:
            targets = (right, left)
        barrier_y = PLATFORM_SWEEP_BARRIER_Y[region]
        fall_y = PLATFORM_SWEEP_FALL_Y[region]
        for target in targets:
            direction = "right" if target > x else "left"
            if not self.sweep_leg(target, direction, barrier_y, fall_y):
                return False
            x = target
        return True

    def legacy_loot_sweep_burst(self) -> int:
        """Old stationary Z/jump burst for positions outside the hunting platforms."""
        before = self.pickup_taps
        self.tap_pickup(LOOT_SWEEP_BURST)
        self.io.tap("alt", self.jitter(0.08, 0.15, lo=0.05), 0.0)
        time.sleep(0.15)
        self.tap_pickup(LOOT_SWEEP_AIR_BURST)
        time.sleep(0.30)
        self.tap_pickup(LOOT_SWEEP_FINISH_BURST)
        return self.pickup_taps - before

    def accept_party_invite(self) -> None:
        """Click the confirm button of a detected party invitation."""
        click = self.chat.take_party_click(time.time())
        if click is None:
            return
        if not self.io.ensure_foreground(timeout=0.6):
            self.log("party invite accept skipped: game lost foreground")
            return
        self.io.update_rect()
        _x, _y, width, height = self.io.client
        x, y = (int(round(click[0])), int(round(click[1])))
        if not (0 <= x < width and 0 <= y < height):
            self.log(f"party invite click skipped: point ({x},{y}) outside client {width}x{height}")
            return
        try:
            self.io.click_client(x, y, settle=0.18)
            self.chat.note_party_clicked()
            total = None
            accept_log = getattr(self, "party_accept_log", None)
            if accept_log is not None:
                try:
                    total = accept_log.record((x, y))
                except Exception as exc:
                    self.log(f"party accept log write failed: {type(exc).__name__}: {exc}")
            suffix = f" (total={total})" if total is not None else ""
            self.log(f"party invite accepted (clicked confirm at {x},{y}){suffix}")
        except Exception as exc:
            self.log(f"party invite click failed: {type(exc).__name__}: {exc}")

    def send_chat_reply(self) -> None:
        """Open the chat bar, type one bounded reply, and send it with Enter."""
        reply = self.chat.take_reply(time.time())
        if reply is None:
            return
        if not self.io.ensure_foreground(timeout=0.8):
            self.chat.restore_reply(reply)
            self.log("chat reply skipped: game lost foreground")
            return
        self.chat.suppress_chat(5.0)
        self.chat.note_sent_reply(reply.text)
        try:
            self.io.tap("enter", self.jitter(0.06, 0.20, lo=0.04), 0.0)
            time.sleep(self.jitter(0.30, 0.25, lo=0.22))
            self.io.type_text(
                reply.text,
                char_delay=self.jitter(0.008, 0.50, lo=0.004),
            )
            time.sleep(self.jitter(0.10, 0.30, lo=0.05))
            self.io.tap("enter", self.jitter(0.06, 0.20, lo=0.04), 0.10)
        except Exception as exc:
            self.log(f"chat reply input failed: {type(exc).__name__}: {exc}")
            try:
                self.io.tap("escape", 0.05, 0.05)
            except Exception:
                pass
            return
        self.chat.log_reply_sent(reply.speaker, reply.text)
        self.log(f"chat reply sent to {reply.speaker}: {reply.text}")

    # --------------------------------------------------------------- actions
    def execute(self, action: Action, obs: Observation, now: float) -> Observation | None:
        kind = action.kind
        # Keep Ctrl held across a transient "nameplate not visible" frame so
        # auto-attack is not interrupted by a perception hiccup.  When holding
        # X/C, release only Ctrl for a skill step so the held skill can keep
        # auto-repeating between captures.
        if self.sitting:
            self.release_ctrl()
        elif kind in ("skill_x", "skill_c"):
            if self.args.hold_skills:
                self.release_ctrl_only()
            else:
                self.release_ctrl()
        elif kind not in ("attack", "wait"):
            self.release_ctrl()
        if kind == "stop":
            return None
        if kind == "accept_party":
            self.accept_party_invite()
            return None
        if kind == "chat_reply":
            self.send_chat_reply()
            return None
        if kind == "drop_down":
            self.drop_through_platform()
            return None
        if kind == "leave_pipe":
            self.io.key_down("left")
            try:
                t0 = time.time()
                while time.time() - t0 < 1.2:
                    time.sleep(0.06)
                    if classify_region(self.read_dot()) != "pipe_right":
                        break
            finally:
                self.io.key_up("left")
            return None
        if kind == "probe_hp":
            if self.sitting:
                self.stand_up()
                time.sleep(0.45)
            self.execute(Action("drink_hp", reason="HP potion probe"), obs, now)
            return None
        if kind == "buff_defense":
            self.io.tap(DEFENSE_BUFF_KEY, self.jitter(0.08, 0.15, lo=0.05), 0.08)
            self.next_defense_buff_at = time.time() + self.defense_buff_interval
            self.log("defense buff refreshed (key 1)")
            return None
        if kind == "loot_sweep":
            taps_before = self.pickup_taps
            region = classify_region(obs.dot) if obs is not None else None
            started = time.time()
            if region in PLATFORM_SWEEP_BOUNDS:
                self.log(f"loot sweep: walking {region} platform end to end")
                completed = self.sweep_current_platform(region, obs.dot)
            else:
                self.legacy_loot_sweep_burst()
                completed = True
            self.pickups += 1
            self.next_pickup_at = time.time() + self.jitter(
                self.args.pickup_interval, 0.30, lo=0.20)
            self.next_loot_sweep_at = time.time() + self.loot_sweep_interval
            taps = self.pickup_taps - taps_before
            elapsed = time.time() - started
            self.log(f"periodic loot sweep {'complete' if completed else 'interrupted'}: "
                     f"{region or 'current spot'}, {taps} Z taps, {elapsed:.1f}s")
            return None
        if kind == "drink_hp":
            if not self.io.ensure_foreground(timeout=0.8):
                self.log("focus lost before HP potion; deferring")
                return None
            self.next_hp_potion_at = time.time() + self.jitter(1.3, 0.25, lo=0.8)
            # A single low gauge frame can happen while the HUD is mid-redraw.
            # Confirm on a fresh HUD read before spending a potion.
            time.sleep(self.jitter(0.18, 0.20, lo=0.08))
            _img, hp2, mp2, exp2 = self.observe_hud()
            if hp2 > self.model.hp_potion_threshold:
                self.log(f"HP potion skipped: reading recovered to {hp2}%")
                self.last_hp = hp2
                return Observation(dot=obs.dot, hp=hp2, mp=mp2, exp=exp2,
                                   foreground=True, player=obs.player,
                                   monsters=obs.monsters, timestamp=time.time())
            before = hp2
            # Red potion animation/network latency can delay the visible HP
            # gain by roughly half a second on this server.
            self.io.tap("delete", self.jitter(0.08, 0.15, lo=0.05),
                        self.jitter(0.48, 0.12, lo=0.38))
            img, new = self.observe()
            self.last_obs = new
            if new.hp <= before:
                # Some potion animations draw the fill a few frames late.
                time.sleep(self.jitter(0.22, 0.20, lo=0.12))
                _img2, hp3, mp3, exp3 = self.observe_hud()
                if hp3 > before:
                    new = Observation(dot=new.dot, hp=hp3, mp=mp3, exp=exp3,
                                      foreground=True, player=new.player,
                                      monsters=new.monsters, timestamp=time.time())
                    self.last_obs = new
            if new.hp > before:
                self.potions_used += 1
                self.potion_failures = 0
                self.last_hp = new.hp
                self.log(f"HP potion ok: {before}% -> {new.hp}% (used {self.potions_used})")
                if self.potions_exhausted:
                    self.potions_exhausted = False
                    self.next_hp_probe_at = 0.0
                    self.log("HP potion probe succeeded; potions are available again")
            else:
                self.last_hp = new.hp
                if self.potions_exhausted:
                    self.log(f"HP potion probe: still empty ({before}% -> {new.hp}%)")
                else:
                    self.potion_failures += 1
                    self.log(f"HP potion not confirmed ({self.potion_failures}/3): "
                             f"{before}% -> {new.hp}%")
                    if self.potion_failures >= 3:
                        self.potions_exhausted = True
                        self.next_hp_probe_at = time.time() + self.hp_probe_interval
                        self.log("HP potions look exhausted; switching to bottom-floor rest")
            time.sleep(self.jitter(0.18, 0.20, lo=0.10))
            return new

        if kind == "drink_mp":
            if not self.io.ensure_foreground(timeout=0.8):
                self.log("focus lost before MP potion; deferring")
                return None
            self.next_blue_potion_at = time.time() + self.jitter(2.0, 0.25, lo=1.2)
            # Confirmation: the MP bar can momentarily read empty while its
            # fill is being redrawn.  Never chain-drink blue potions on a
            # single-frame glitch.
            time.sleep(self.jitter(0.18, 0.20, lo=0.08))
            _img, hp2, mp2, exp2 = self.observe_hud()
            if mp2 > self.model.mp_potion_threshold:
                self.log(f"MP potion skipped: reading recovered to {mp2}%")
                return Observation(dot=obs.dot, hp=hp2, mp=mp2, exp=exp2,
                                   foreground=True, player=obs.player,
                                   monsters=obs.monsters, timestamp=time.time())
            before = mp2
            self.io.tap("insert", self.jitter(0.08, 0.15, lo=0.05),
                        self.jitter(0.48, 0.12, lo=0.38))
            img, new = self.observe()
            self.last_obs = new
            if new.mp <= before:
                time.sleep(self.jitter(0.22, 0.20, lo=0.12))
                _img2, hp3, mp3, exp3 = self.observe_hud()
                if mp3 > before:
                    new = Observation(dot=new.dot, hp=hp3, mp=mp3, exp=exp3,
                                      foreground=True, player=new.player,
                                      monsters=new.monsters, timestamp=time.time())
                    self.last_obs = new
            if new.mp > before:
                self.blue_used += 1
                self.blue_failures = 0
                self.log(f"MP potion ok: {before}% -> {new.mp}% (used {self.blue_used})")
            else:
                self.blue_failures += 1
                self.log(f"MP potion not confirmed ({self.blue_failures}/3): {before}% -> {new.mp}%")
                if self.blue_failures >= 3:
                    self.blue_exhausted = True
                    self.log("MP potions look exhausted; skills will fall back to Ctrl when MP is low")
            time.sleep(self.jitter(0.18, 0.20, lo=0.10))
            return new

        if kind == "sit":
            if not self.sitting:
                # The client refuses to start a rest immediately after taking
                # damage (and sometimes right after an attack animation). Wait
                # for a calm moment, otherwise a "=" press is silently lost.
                if (time.time() - self.last_damage_time < 2.5 or
                        time.time() - self.last_attack_time < 1.0):
                    time.sleep(self.jitter(0.30, 0.20, lo=0.18))
                    return None
                self.io.tap("=", self.jitter(0.07, 0.15, lo=0.045),
                            self.jitter(0.32, 0.15, lo=0.22))
                self.sitting = True
                self.sit_since = time.time()
                self.sit_start_hp = obs.hp
                self.log(f"sit to recover at HP {obs.hp}%")
            return None

        if kind == "stand":
            self.stand_up()
            return None

        if kind == "attack":
            d = 1 if action.direction >= 0 else -1
            if self.sitting:
                self.stand_up(d)
            # Switching from a held X/C to basic attacks must stop the skill,
            # otherwise the client keeps spending MP on it.
            if self.skill_held:
                self.release_skill()
            if self.facing != d:
                # Release the held attack while turning, then press it again.
                self.release_ctrl()
                self.io.tap("left" if d < 0 else "right",
                            self.jitter(0.035, 0.15, lo=0.02),
                            self.jitter(0.03, 0.20, lo=0.01))
                self.facing = d
            if self.args.attack_hold:
                # Holding Ctrl makes the client auto-repeat basic attacks at
                # the legal attack speed.  Polling continues while the key is
                # held; the control key is released before every movement.
                self.hold_ctrl()
                time.sleep(self.jitter(0.06, 0.25, lo=0.03))
                return None
            self.io.tap("ctrl", self.jitter(0.09, 0.15, lo=0.06),
                        self.jitter(0.05, 0.20, lo=0.02))
            self.attacks += 1
            self.last_attack_time = time.time()
            time.sleep(self.jitter(0.36, 0.20, lo=0.24))
            return None

        if kind in ("skill_x", "skill_c"):
            d = 1 if action.direction >= 0 else -1
            if self.sitting:
                self.stand_up(d)
            if self.facing != d:
                if self.skill_held:
                    self.release_skill()
                self.io.tap("left" if d < 0 else "right",
                            self.jitter(0.035, 0.15, lo=0.02),
                            self.jitter(0.03, 0.20, lo=0.01))
                self.facing = d
            key = "x" if kind == "skill_x" else "c"
            if self.args.hold_skills:
                # The client auto-repeats a held skill at its legal attack
                # speed.  Keep it held across observations; the next policy
                # tick releases it for movement, potions, or a different skill.
                self.hold_skill(key)
                return None
            self.release_skill()
            self.io.tap(key, self.jitter(0.09, 0.15, lo=0.06),
                        self.jitter(0.05, 0.20, lo=0.02))
            self.attacks += 1
            self.skill_casts[key] += 1
            self.last_attack_time = time.time()
            self.skill_ready_at = time.time() + self.skill_cooldown
            time.sleep(self.jitter(0.22, 0.20, lo=0.15))
            return None

        if kind == "pickup":
            # A single tap picks only one drop; send a short series of Z taps
            # so a pile left by the last kill is collected before moving on.
            burst = max(1, int(self.args.pickup_burst))
            self.tap_pickup(burst)
            self.pickups += 1
            self.next_pickup_at = time.time() + self.jitter(self.args.pickup_interval, 0.30, lo=0.20)
            self.log(f"pickup burst #{self.pickups}: {burst} short Z taps")
            return None

        if kind in ("approach", "patrol"):
            d = 1 if action.direction >= 0 else -1
            duration = action.duration or (0.10 if kind == "approach" else 0.09)
            duration = max(0.03, min(0.22, self.jitter(duration, 0.15)))
            if self.sitting:
                self.stand_up(d)
            self.io.tap("left" if d < 0 else "right", duration,
                        self.jitter(0.06, 0.25, lo=0.03))
            self.facing = d
            return None

        if kind == "evade":
            d = 1 if action.direction >= 0 else -1
            if self.sitting:
                self.stand_up(d)
            self.io.tap("left" if d < 0 else "right", self.jitter(0.14, 0.2, lo=0.09),
                        self.jitter(0.07, 0.25, lo=0.04))
            self.facing = d
            return None

        if kind in ("wait",):
            if self.skill_held:
                self.release_skill()
            time.sleep(self.jitter(0.28, 0.20, lo=0.18))
            return None
        time.sleep(0.15)
        return None

    # ------------------------------------------------------------------ main
    def run(self) -> int:
        self.io.focus(settle=0.2)
        img, obs = self.observe()
        self.last_obs = obs
        initial_region = classify_region(obs.dot)
        if initial_region in ("ground_left", "ground_middle", "ground_right", "pipe_right"):
            if self.recover_from_ground():
                img, obs = self.observe()
                self.last_obs = obs
                initial_region = classify_region(obs.dot)
        elif initial_region in ("top", "aframe"):
            if self.descend_from_top():
                img, obs = self.observe()
                self.last_obs = obs
                initial_region = classify_region(obs.dot)
        initial_floor = classify_hunting_floor(obs.dot[1])
        if initial_floor is None or initial_floor != initial_region:
            self.log(f"starting dot {obs.dot} is not on a huntable platform (region={initial_region}); aborting")
            return 2
        self.floor = initial_floor
        self.floor_dwell_target = self.sample_floor_dwell()
        self.empty_switch_target = self.sample_empty_switch()
        self.last_hp = obs.hp
        self.last_exp = obs.exp
        self.floor_arrival_time = time.time()
        self.last_target_time = time.time()
        self.switch_retry_at = time.time() + 2.0
        self.save_capture(img, f"start_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        self.log(f"live bot started on {self.floor}: dot={tuple(round(v, 2) for v in obs.dot)} "
                 f"player={obs.player} hp={obs.hp} mp={obs.mp} exp={obs.exp:.2f}% dry={self.potions_are_dry()}")
        self.next_capture_at = (
            time.time() + self.capture_interval if self.capture_interval > 0 else 0.0
        )
        self.chat.start()
        last_exp = obs.exp

        while True:
            now = time.time()
            self.load_tuning()
            self.chat.refresh()
            if self.requested_stop():
                self.log(f"stop requested: {self.stop_reason}")
                break
            self.iteration += 1
            try:
                img, obs = self.observe()
            except LieDetectorDetected:
                self.release_ctrl()
                self.log("lie detector detected during observation; handing off to auto-solver")
                raise
            except Exception as exc:
                self.release_ctrl()
                self.log(f"observation failed: {type(exc).__name__}: {exc}")
                time.sleep(0.25)
                try:
                    self.io.focus(settle=0.05)
                except Exception:
                    pass
                continue

            # Level-up detection from the EXP bar resetting.
            if last_exp > 60.0 and obs.exp < 35.0:
                self.level_ups += 1
                shot = self.save_capture(img, f"levelup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                self.log(f"LEVEL UP likely: EXP {last_exp:.2f}% -> {obs.exp:.2f}% (screenshot {shot})")
            last_exp = obs.exp
            self.last_exp = obs.exp
            if obs.hp < self.last_hp:
                self.last_damage_time = now

            region = classify_region(obs.dot)
            dry = self.potions_are_dry()
            if self.dry_rest_mode:
                if obs.hp >= self.model.hp_resume_threshold and not self.sitting:
                    self.dry_rest_mode = False
                    self.log("bottom-floor rest complete; returning to the hunting floor")
                elif (region not in SAFE_REST_REGIONS and
                      region not in ("top", "aframe") and
                      now - self.dry_rest_since > DRY_REST_DESCENT_TIMEOUT):
                    self.dry_rest_mode = False
                    self.dry_rest_cooldown_until = now + DRY_REST_COOLDOWN
                    self.log("bottom-floor rest aborted: could not reach the bottom floor; "
                             "falling back to normal dry-potion survival")
            elif (dry and obs.hp <= self.model.hp_rest_threshold and
                  now >= self.dry_rest_cooldown_until):
                self.dry_rest_mode = True
                self.dry_rest_since = now
                self.log(f"HP potions dry and HP {obs.hp}% low; heading to the bottom rest floor")

            # Automatically recover if knockback shoves the character off the
            # raised platforms.  The recovery methods release every held key
            # before returning.
            if region in GROUND_REGIONS and not self.dry_rest_mode:
                self.log(f"knocked off platform to {region} at dot={obs.dot}; starting recovery")
                if self.recover_from_ground():
                    img, obs = self.observe()
                    self.last_obs = obs
                    region = classify_region(obs.dot)
                else:
                    shot = self.save_capture(img, f"recovery_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                    self.log(f"ground recovery failed (dot={obs.dot}) ({shot}); stopping")
                    self.stop_reason = "ground recovery failed"
                    break
            elif region in ("top", "aframe"):
                self.log(f"on {region} at dot={obs.dot}; returning to a huntable floor")
                if self.descend_from_top():
                    img, obs = self.observe()
                    self.last_obs = obs
                    region = classify_region(obs.dot)
                else:
                    shot = self.save_capture(img, f"descent_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                    self.log(f"descent from top failed (dot={obs.dot}) ({shot}); stopping")
                    self.stop_reason = "top descent failed"
                    break
            on_ground = region in GROUND_REGIONS
            new_floor = classify_hunting_floor(obs.dot[1])
            if new_floor is not None:
                if new_floor != self.floor:
                    self.log(f"floor changed: {self.floor} -> {new_floor} at dot {obs.dot}")
                    self.floor_arrival_time = now
                    self.last_target_time = now
                    self.switch_retry_at = now + 2.0
                    self.floor_dwell_target = self.sample_floor_dwell()
                    self.empty_switch_target = self.sample_empty_switch()
                self.floor = new_floor
                self.floor_unknown_since = None
            elif self.dry_rest_mode and on_ground:
                self.floor = region
                self.floor_unknown_since = None
            elif self.floor_unknown_since is None:
                self.floor_unknown_since = now
            elif now - self.floor_unknown_since > 2.0 and not self.dry_rest_mode:
                shot = self.save_capture(img, f"offfloor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                self.log(f"character left the supported floors (dot={obs.dot}, hp={obs.hp}); stopping ({shot})")
                self.stop_reason = "left supported floor"
                break

            self.last_obs = obs
            same = self.model.same_floor(obs, obs.monsters)
            if same and obs.player is not None:
                self.last_target_time = now

            # Never linger at the extreme edge of a platform: a knockback can
            # otherwise push the character off while we are busy attacking.
            if (not self.dry_rest_mode and self.floor in ("second", "third") and
                    obs.player is not None and
                    not (164.5 <= obs.dot[1] < 171.5) and
                    (obs.dot[0] < 66.0 or obs.dot[0] > 132.0)):
                try:
                    self.ensure_safe_center(obs.dot)
                except LieDetectorDetected:
                    self.release_ctrl()
                    self.log("lie detector detected while centering; handing off to auto-solver")
                    raise
                except Exception as exc:
                    self.release_ctrl()
                    self.log(f"centering failed: {type(exc).__name__}: {exc}")
                    time.sleep(0.2)
                continue

            # Alternate between the two hunting floors so monsters do not pile
            # up indefinitely on whichever floor we are not visiting.
            sweep_pending = self.loot_sweep_due(
                now, player_visible=obs.player is not None, region=region, hp=obs.hp)
            if (not self.dry_rest_mode and self.args.switch_floors and
                    not sweep_pending and
                    self.floor in ("second", "third") and
                    now >= self.switch_retry_at and not self.sitting and
                    obs.hp >= 50 and self.travel_safe_enough(obs.hp)):
                idle = now - self.last_target_time
                dwell = now - self.floor_arrival_time
                switch_reason = ""
                if (self.args.empty_switch > 0 and obs.player is not None and
                        idle >= self.empty_switch_target and dwell >= 8.0):
                    switch_reason = f"no same-floor target for {idle:.1f}s"
                elif dwell >= self.floor_dwell_target:
                    switch_reason = f"floor dwell {dwell:.1f}s"
                if switch_reason:
                    target_floor = "third" if self.floor == "second" else "second"
                    self.log(f"floor switch: {self.floor} -> {target_floor} ({switch_reason})")
                    self.release_ctrl()
                    try:
                        if self.floor == "third":
                            switched = self.climb_third_to_second()
                        else:
                            switched = self.drop_second_to_third()
                    except LieDetectorDetected:
                        self.release_ctrl()
                        self.log("lie detector detected during floor switch; handing off to auto-solver")
                        raise
                    except Exception as exc:
                        self.release_ctrl()
                        self.log(f"floor switch error: {type(exc).__name__}: {exc}")
                        switched = False
                    self.switch_retry_at = time.time() + 6.0
                    self.log(f"floor switch {'complete' if switched else 'failed'}")
                    if not switched:
                        try:
                            self.save_capture(
                                img,
                                f"floor_switch_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                            )
                        except Exception:
                            pass
                    continue

            # Occasionally pause briefly in a safe gap.  This is a best-effort
            # humanization measure to break up machine-perfect input cadence.
            if not self.dry_rest_mode:
                self.maybe_mouse_fidget(obs, now)
                if self.maybe_micro_break(obs, same, now):
                    continue

            lo, hi = 68.0, 128.0
            action = None
            if self.chat.party_click_due(now):
                action = Action("accept_party", reason="confirming party invitation",
                                score=1650.0)
            elif self.dry_rest_mode:
                if region not in SAFE_REST_REGIONS:
                    if self.sitting:
                        action = Action("stand", reason="standing to move to the bottom rest floor",
                                        score=1700.0)
                    elif region == "pipe_right":
                        action = Action("leave_pipe",
                                        reason="potions dry; walking off the pipe to the bottom floor",
                                        score=1700.0)
                    elif region in ("second", "third") or 145.0 <= obs.dot[1] < 184.0:
                        action = Action("drop_down",
                                        reason="potions dry; dropping to the bottom rest floor",
                                        score=1700.0)
                    else:
                        action = Action("wait", reason="potions dry; aligning with the bottom floor",
                                        score=500.0)
                elif self.hp_probe_due(obs, now):
                    action = Action("probe_hp", reason="testing for refilled HP potions",
                                    score=1900.0)
                    self.next_hp_probe_at = now + self.hp_probe_interval
            elif self.defense_buff_due(now, obs.player is not None):
                action = Action("buff_defense", reason="refresh defense buff",
                                score=1500.0)
            elif (not self.sitting and obs.player is not None
                  and obs.hp > self.model.hp_potion_threshold
                  and self.chat.reply_due(now)):
                action = Action("chat_reply", reason="short nearby chat reply",
                                score=1475.0)
            elif self.loot_sweep_due(now, player_visible=obs.player is not None,
                                      region=region, hp=obs.hp):
                action = Action("loot_sweep", reason="periodic pickup sweep",
                                score=1450.0)
            if action is None:
                action = self.model.decide(
                    obs, same, (lo, hi),
                    sitting=self.sitting, facing=self.facing,
                    dry=dry, last_hp=self.last_hp,
                    sit_since=self.sit_since, sit_start_hp=self.sit_start_hp,
                    now=now, stopped=False,
                    mp=obs.mp, blue_dry=self.blue_potions_are_dry(),
                    skills_ready=(True if self.args.hold_skills else
                                  time.time() >= self.skill_ready_at),
                    held_skill=(f"skill_{self.skill_held}" if self.skill_held else None),
                    skill_switch_allowed=(self.skill_held is None or
                                          now - self.skill_selected_at >= self.args.skill_min_hold),
                    hp_potion_ready=now >= self.next_hp_potion_at,
                    mp_potion_ready=now >= self.next_blue_potion_at,
                    dry_rest=(self.dry_rest_mode and region in SAFE_REST_REGIONS),
                )
            if not self.dry_rest_mode and self.loot_opportunity(obs, action, same, now):
                action = Action("pickup", reason="auto pickup nearby drops", score=55.0)
            self.last_decision = action

            # Log meaningful decision changes, not every 0.25 s of sameness.
            decision_key = (action.kind, action.reason, action.direction,
                            len(same), obs.hp // 5, self.sitting)
            if self.iteration <= 3 or decision_key != self.last_decision_key or \
                    (self.iteration % 20 == 0):
                target = action.target
                tdesc = ""
                if target:
                    tdesc = f" {target['kind']} x={target['x']:.0f} dx={target['dist']:.0f}"
                self.log(f"[{self.iteration}] {action.kind} ({action.reason}) score={action.score:.1f} "
                         f"dot=({obs.dot[0]:.2f},{obs.dot[1]:.2f}) hp={obs.hp} mp={obs.mp} "
                         f"exp={obs.exp:.2f}% same={len(same)}{tdesc}")
                self.last_decision_key = decision_key

            if (self.capture_interval > 0 and self.next_capture_at
                    and now >= self.next_capture_at):
                self.next_capture_at = now + self.capture_interval
                shot = self.save_capture(img, f"live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                self.log(f"periodic capture {shot}")
            else:
                shot = ""

            self.write_status(obs, action, same, shot=shot, now=now)
            try:
                after = self.execute(action, obs, now)
            except LieDetectorDetected:
                self.release_ctrl()
                self.log("lie detector detected while executing action; handing off to auto-solver")
                raise
            except Exception as exc:
                self.release_ctrl()
                self.log(f"action {action.kind} failed: {type(exc).__name__}: {exc}")
                time.sleep(0.2)
                after = None
            if after is not None:
                self.last_obs = after
                self.last_hp = after.hp
            else:
                # If we did not take an after-action snapshot, use the last
                # observation for next-tick damage comparison.
                self.last_hp = obs.hp

            if time.time() - self.start_time > self.args.max_runtime and self.args.max_runtime > 0:
                self.log("max runtime reached")
                break

        try:
            self.release_ctrl()
            self.io.close()
        except Exception:
            pass
        self.log(f"live bot stopped: {self.stop_reason}")
        return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default=None,
                    help="tuning JSON path (the control panel supplies this for live tuning)")
    ap.add_argument("--chat-settings", default=None,
                    help="chat-assistant JSON path (API key and auto-reply/party switches)")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="stop after N seconds (0 = run until STOP/F9)")
    ap.add_argument("--max-runtime", type=float, default=0.0)
    ap.add_argument("--dry", action="store_true", help="pretend all HP potions are gone")
    ap.add_argument("--hp-potion", type=int,
                    default=int(tuning.DEFAULT_TUNING["hp_potion"]))
    ap.add_argument("--hp-rest", type=int, default=65)
    ap.add_argument("--hp-resume", type=int, default=90)
    ap.add_argument("--attack-range", type=float, default=155.0)
    ap.add_argument("--desired-range", type=float, default=110.0)
    ap.add_argument("--safe-rest-gap", type=float, default=280.0)
    ap.add_argument("--attack-hold", action=argparse.BooleanOptionalAction, default=True,
                    help="hold Ctrl for auto-repeat (default) or use paced taps")
    ap.add_argument("--hold-skills", action=argparse.BooleanOptionalAction, default=True,
                    help="hold X/C for auto-repeat at legal attack speed (default)")
    ap.add_argument("--auto-pickup", action=argparse.BooleanOptionalAction, default=True,
                    help="tap Z while moving/patrolling with no monster in reach")
    ap.add_argument("--pickup-interval", type=float,
                    default=float(tuning.DEFAULT_TUNING["pickup_interval"]),
                    help="nominal seconds between automatic Z pickup bursts")
    ap.add_argument("--pickup-burst", type=int, default=6,
                    help="short Z taps per automatic pickup burst (default 6)")
    ap.add_argument("--humanize", action=argparse.BooleanOptionalAction, default=True,
                    help="randomize timing/dwell and insert occasional safe pauses")
    ap.add_argument("--mp-potion", type=int,
                    default=int(tuning.DEFAULT_TUNING["mp_potion"]),
                    help="use a blue potion when MP%% is at or below this value")
    ap.add_argument("--defense-buff-interval", type=float,
                    default=float(tuning.DEFAULT_TUNING["defense_buff_interval"]),
                    help="seconds between defense-buff key presses")
    ap.add_argument("--loot-sweep-interval", type=float,
                    default=float(tuning.DEFAULT_TUNING["loot_sweep_interval"]),
                    help="seconds between periodic loot sweeps")
    ap.add_argument("--loot-sweep-coverage", type=int,
                    default=int(tuning.DEFAULT_TUNING["loot_sweep_coverage"]),
                    help="percent of each platform to scan from its center (default 80)")
    ap.add_argument("--capture-interval", type=float,
                    default=float(tuning.DEFAULT_TUNING["capture_interval"]),
                    help="seconds between periodic captures; 0 captures only on events")
    ap.add_argument("--capture-limit-mb", type=int,
                    default=int(tuning.DEFAULT_TUNING["capture_limit_mb"]),
                    help="maximum total size of bot/captures images before oldest are pruned")
    ap.add_argument("--hp-probe-interval", type=float,
                    default=float(tuning.DEFAULT_TUNING["hp_probe_interval"]),
                    help="seconds between dry-potion probe attempts")
    ap.add_argument("--skill-cooldown", type=float, default=1.5,
                    help="minimum seconds between X/C skill casts")
    ap.add_argument("--skill-min-hold", type=float, default=0.7,
                    help="minimum seconds before switching between held X and C")
    ap.add_argument("--skill-x-min-mp", type=int, default=8)
    ap.add_argument("--skill-c-min-mp", type=int, default=8)
    ap.add_argument("--skill-x-min-mp-dry", type=int, default=45,
                    help="minimum MP for X when blue potions are exhausted")
    ap.add_argument("--skill-c-min-mp-dry", type=int, default=22,
                    help="minimum MP for C when blue potions are exhausted")
    ap.add_argument("--group-min", type=int, default=2,
                    help="minimum monsters on one side for C group attack")
    ap.add_argument("--blue-dry", action="store_true",
                    help="pretend all blue MP potions are gone")
    ap.add_argument("--switch-floors", action=argparse.BooleanOptionalAction, default=True,
                    help="alternate between second and third floors for farming")
    ap.add_argument("--floor-dwell", type=float,
                    default=float(tuning.DEFAULT_TUNING["floor_dwell"]),
                    help="seconds to farm a floor before moving to the other")
    ap.add_argument("--empty-switch", type=float,
                    default=float(tuning.DEFAULT_TUNING["empty_switch"]),
                    help="seconds with no same-floor target before moving")
    ap.add_argument("--auto-solve-lie", action=argparse.BooleanOptionalAction, default=True,
                    help="try to pass the lie-detector mini-game instead of stopping")
    ap.add_argument("--lie-max-seconds", type=float, default=45.0,
                    help="maximum seconds to spend on one lie-detector mini-game")
    ap.add_argument("--nameplate", default=str(ROOT / "bot" / "nameplate.png"),
                    help="grayscale character nameplate template (create with tools/capture_nameplate.py)")
    ap.add_argument("--lie-popup-template", default=str(ROOT / "bot" / "lie_detector.png"),
                    help="lie-detector preparation dialog template image")
    return ap.parse_args()


def _alert_beep() -> None:
    if winsound is not None:
        try:
            winsound.MessageBeep(winsound.MB_ICONHAND)
        except Exception:
            pass


def _screen_state(bot) -> str:
    """Classify the current screen for post-lie-detector recovery."""
    try:
        img = bot.io.capture(focus=True)
        arr = np.asarray(img)
        if arr.ndim != 3:
            return "unknown"
        dark = float((arr[:, :, :3].astype(np.float32).mean(axis=2) < 35.0).mean())
        if dark >= 0.65:
            return "dark"
        if bot.v.is_lie_detector(img):
            return "prep"
        if minigame_box_visible(img):
            return "minigame"
        if success_dialog_click_point(img) is not None:
            return "success"
        try:
            find_player_dot(arr)
        except Exception:
            return "unknown"
        try:
            hp, _mp, exp = read_hud(arr)
        except Exception:
            return "unknown"
        # A partially obscured or mis-cropped capture can still contain a
        # yellow blob and pass the minimap-dot test while the HUD boxes read
        # as zeros.  Do not resume farming on that kind of frame.
        if hp <= 0 or exp <= 0:
            return "unknown"
        return "normal"
    except Exception:
        return "unknown"


def _wait_after_lie(bot, timeout: float = 10.0) -> str:
    """Wait for a stable normal map or a persistently dark jail screen."""
    deadline = time.time() + timeout
    started = time.time()
    normal_streak = dark_streak = success_streak = 0
    last = "unknown"
    while time.time() < deadline:
        last = _screen_state(bot)
        if last == "normal":
            normal_streak += 1
            dark_streak = success_streak = 0
            # Do not accept the map until the result dialog / transition has
            # had a moment to appear; otherwise a fast normal frame just
            # before the success dialog would skip the confirmation click.
            if normal_streak >= 2 and time.time() - started >= 0.6:
                return "normal"
        elif last == "dark":
            dark_streak += 1
            normal_streak = success_streak = 0
            if dark_streak >= 6:
                return "dark"
        elif last == "success":
            success_streak += 1
            normal_streak = dark_streak = 0
            if success_streak >= 2:
                return "success"
        elif last in ("prep", "minigame"):
            return last
        else:
            normal_streak = dark_streak = success_streak = 0
        time.sleep(0.25)
    return last


def _click_lie_success_dialog(bot) -> bool:
    """Click the success dialog's 确认 button (modal blocks all other input)."""
    try:
        img = bot.io.capture(focus=True)
        point = success_dialog_click_point(img)
        if point is None:
            return False
        x, y, score = point
        bot.io.update_rect()
        _ox, _oy, cw, ch = bot.io.client
        if cw <= 0 or ch <= 0:
            return False
        px = int(round(x * cw / float(PLAY_W)))
        py = int(round(y * ch / float(PLAY_H)))
        bot.log(f"lie detector success dialog confirmed (match={score:.2f}); "
                f"clicking confirm at client ({px},{py})")
        bot.io.click_client(px, py, settle=0.25)
        time.sleep(0.25)
        return True
    except Exception as exc:
        bot.log(f"lie detector success dialog click failed: "
                f"{type(exc).__name__}: {exc}")
        return False


def _run_with_lie_solver(bot) -> int:
    while True:
        try:
            return bot.run()
        except LieDetectorDetected:
            bot.release_ctrl()
            try:
                bot.io.release_all_keys()
            except Exception:
                pass
            if not bot.args.auto_solve_lie:
                bot.log("lie detector auto-solver disabled; stopping automation")
                return 3
            bot.log("lie detector detected; attempting auto-solver instead of exiting")
            for attempt in range(1, 3):
                runner = LieDetectorRunner(bot.io, log=bot.log, beep=_alert_beep)
                try:
                    result = runner.solve(max_seconds=bot.args.lie_max_seconds)
                except Exception as exc:
                    bot.log(f"lie detector solver error: {type(exc).__name__}: {exc}")
                    result = {"outcome": "error", "detail": str(exc)}
                bot.log(f"lie detector attempt {attempt}: outcome={result.get('outcome')} "
                        f"detail={result.get('detail')}")
                outcome = result.get("outcome")
                state = _wait_after_lie(bot, timeout=10.0)
                bot.log(f"post-lie screen state: {state}")
                success_proven = False
                if state == "success":
                    success_proven = True
                    bot.log("lie detector success dialog detected; game confirmed the pass")
                    for click_attempt in range(1, 3):
                        if not _click_lie_success_dialog(bot):
                            bot.log("success dialog disappeared before we could click it")
                            state = _wait_after_lie(bot, timeout=4.0)
                            bot.log(f"post-lie screen state after dialog vanished: {state}")
                            break
                        state = _wait_after_lie(bot, timeout=8.0)
                        bot.log(f"post-lie screen state after confirm click "
                                f"{click_attempt}: {state}")
                        if state != "success":
                            break
                if state == "normal" and (success_proven or outcome == "completed"):
                    bot.reset_after_lie_detector()
                    bot.log("normal map confirmed; resuming automation")
                    break
                if outcome != "completed" and not success_proven:
                    # no_box / timeout / error means we did not actually see
                    # and follow the mini-game.  Seeing a normal-looking map
                    # alone is not proof of success; the game may still be in
                    # a transition, or the user may have solved and dismissed
                    # the result dialog by hand.  Never silently resume
                    # automation in that case.
                    if state in ("prep", "minigame") and attempt < 2:
                        bot.log(f"lie detector solver inconclusive ({outcome}) while "
                                f"minigame still visible ({state}); retrying solver")
                        continue
                    bot.stop_reason = f"lie detector not auto-solved ({outcome})"
                    bot.log(f"lie detector not auto-solved (outcome={outcome}, "
                            f"state={state}); automation paused with evidence saved")
                    return 3
                if state == "dark":
                    bot.stop_reason = "lie detector failed"
                    bot.log("lie detector failed/jailed; automation paused with evidence saved")
                    return 3
                if state in ("prep", "minigame") and attempt < 2:
                    bot.log(f"lie detector still visible ({state}); retrying solver")
                    continue
                if state == "success":
                    bot.stop_reason = "lie detector success dialog not dismissed"
                    bot.log("lie detector success dialog is still visible after clicking; "
                            "automation paused with evidence saved")
                    return 3
                bot.stop_reason = "lie detector unresolved"
                bot.log(f"lie detector unresolved ({state}); automation paused with evidence saved")
                return 3
            else:
                return 3
            continue
        except Exception as exc:
            bot.release_ctrl()
            try:
                bot.io.release_all_keys()
            except Exception:
                pass
            bot.log(f"live bot crashed: {type(exc).__name__}: {exc}")
            return 4


if __name__ == "__main__":
    bot = None
    try:
        try:
            bot = LiveBot(parse_args())
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"Startup failed: {exc}", file=sys.stderr)
            sys.exit(2)
        sys.exit(_run_with_lie_solver(bot))
    finally:
        if bot is not None:
            try:
                bot.chat.stop()
            except Exception:
                pass
