"""Optional low-level RL combat session integrated with the live controller."""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch

from bot.rl.actions import ACTION_NAMES, N_ACTIONS, KeyController
from bot.rl.config import RlConfig
from bot.rl.data import RolloutRecorder
from bot.rl.history import (history_input_channels, history_tier,
                            stack_history_frames)
from bot.rl.model import aux_to_tensor, image_to_tensor, load_checkpoint
from bot.rl.observation import extract_local_crop, make_rl_observation
from bot.rl.rewards import RewardTracker, validate_mode


@dataclass(frozen=True)
class RlDecision:
    action_id: int
    name: str
    logprob: float
    value: float
    targets_in_range: int = 0
    face_direction: int = 0
    targets_reassessed: bool = False


class RlCombatSession:
    """Infer low-level keys, shape rewards, and optionally record PPO data.

    The legacy controller remains responsible for safety actions, floor
    traversal, potions and rest.  This session only replaces the local
    combat/navigation decision and keeps its own held-key state.
    """

    def __init__(self, *, policy_path: str | Path, config: RlConfig, io: Any,
                 mode: str | None = None, record_dir: str | Path | None = None,
                 deterministic: bool = False, threads: int = 2,
                 debug_dir: str | Path | None = None,
                 player_locator: Callable[[Any], tuple[float, float] | None] | None = None,
                 target_analyzer: Callable[[Any, str], tuple[int, int] | None] | None = None,
                 log: Callable[[str], None] = print):
        torch.set_num_threads(max(1, int(threads)))
        self.io = io
        self.log_callback = log
        self.policy_path = Path(policy_path)
        self.model, self.payload = load_checkpoint(self.policy_path)
        self.model.eval()
        if self.model.n_actions != N_ACTIONS:
            raise ValueError("checkpoint action count does not match this action map")
        if self.model.aux_dim != 2 + N_ACTIONS:
            raise ValueError("checkpoint auxiliary dimension does not match this state")
        self.history_frames = int(self.model.history_frames)
        self.input_channels = int(self.model.input_channels)
        if self.input_channels != history_input_channels(self.history_frames):
            raise ValueError("checkpoint input channels do not match its history tier")
        self.checkpoint_mode = self.payload.get("mode")
        self.mode = validate_mode(mode or self.checkpoint_mode or "balanced")
        self.deterministic = bool(deterministic)
        if self.deterministic and record_dir:
            raise ValueError("deterministic RL runs cannot be recorded for PPO")
        # The input tensor size is fixed by the checkpoint.  Only the native
        # crop size can change at runtime; it is interpolated to this size.
        self.config = RlConfig(
            crop_width=config.crop_width,
            crop_height=config.crop_height,
            input_width=self.model.input_width,
            input_height=self.model.input_height,
            player_y_offset=config.player_y_offset,
            action_interval=config.action_interval,
            history_interval=config.history_interval,
        )
        self.recorder = None
        self.record_dir = Path(record_dir) if record_dir else None
        if self.record_dir is not None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            self.recorder = RolloutRecorder(
                self.record_dir,
                # Keep a normal long live session in one trajectory chunk so
                # PPO does not have to bootstrap at arbitrary file boundaries.
                # Sessions much longer than this still flush in chunks.
                max_steps=8192,
                metadata={
                    "source": "rl",
                    "mode": self.mode,
                    "checkpoint_mode": self.checkpoint_mode,
                    "input_height": self.model.input_height,
                    "input_width": self.model.input_width,
                    "crop_width": self.config.crop_width,
                    "crop_height": self.config.crop_height,
                    "player_y_offset": self.config.player_y_offset,
                    "input_channels": self.input_channels,
                    "history_frames": self.history_frames,
                    "history_tier": history_tier(self.history_frames),
                    "history_interval_target_seconds": self.config.history_interval,
                    "history_sampling": (
                        "interval" if self.history_frames > 1
                        and self.config.history_interval > 0 else "decision"),
                    "action_interval": self.config.action_interval,
                    "action_names": list(ACTION_NAMES),
                    "policy_path": str(self.policy_path),
                    "deterministic": self.deterministic,
                },
            )
        self.tracker = RewardTracker(self.mode)
        self.key_controller = KeyController(io)
        self.prev_action = 0
        self.pending: dict[str, Any] | None = None
        self.completed: dict[str, Any] | None = None
        self.total_transitions = 0
        self.episodes = 0
        self._episode_transitions = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.last_reward_parts: dict[str, float] = {}
        self._history_images: deque[Any] = deque(maxlen=max(1, self.history_frames))
        self._history_times: deque[float] = deque(maxlen=max(1, self.history_frames))
        self._history_deltas: list[float] = []
        self._debug_history: list[dict[str, Any]] = []
        self._last_debug_transition = 0
        self.debug_dir = Path(debug_dir) if debug_dir else None
        self.status_writer = None
        self._debug_frames: list[dict[str, Any]] = []
        self.player_locator = player_locator
        self.target_analyzer = target_analyzer
        self._last_capture_frame: Any = None
        self.occluded_steps = 0
        self.total_action_steps = 0
        self._last_logged = 0
        self._closed = False
        self.started_at = time.time()
        if self.debug_dir is not None:
            try:
                self._init_debug_status()
            except Exception as exc:
                self.log_callback(
                    "RL debug status disabled: %s: %s"
                    % (type(exc).__name__, exc))
                self.debug_dir = None
                self.status_writer = None
        self.log_callback(
            "RL combat session loaded: mode=%s checkpoint=%s "
            "crop=%dx%d input=%dx%d history=%d (%s) history_interval=%.3f "
            "deterministic=%s"
            % (self.mode, self.checkpoint_mode, self.config.crop_width,
               self.config.crop_height, self.config.input_width,
               self.config.input_height, self.history_frames,
               history_tier(self.history_frames),
               self.config.history_interval, self.deterministic)
        )

    # --------------------------------------------------------------- debugging
    def _init_debug_status(self) -> None:
        if self.debug_dir is None:
            return
        from bot.rl.debug import StatusWriter, input_payload

        self.status_writer = StatusWriter(
            self.debug_dir / "rollout_status.json",
            kind="rollout",
            stage="live_rollout",
            policy=str(self.policy_path),
            mode=self.mode,
            deterministic=self.deterministic,
            input=input_payload(
                self.model, self.config,
                history_frames=self.history_frames,
                interval_note=(
                    "measured between consecutive motion-history frames; "
                    "action_interval is the minimum key-hold time"
                ),
            ),
            frames=[],
            history=[],
        )

    def _history_interval_mean(self) -> float | None:
        if not self._history_deltas:
            return None
        return float(sum(self._history_deltas) / len(self._history_deltas))

    def _publish_debug(self, *, final: bool = False) -> None:
        if self.status_writer is None or self.debug_dir is None:
            return
        from bot.rl.debug import input_payload, save_frame_set

        frames = list(self._history_images)
        times = list(self._history_times)
        frame_entries: list[dict[str, Any]] = []
        if frames:
            current_time = self._history_times[-1] if times else time.time()
            ages = [max(0.0, current_time - stamp) for stamp in times]
            labels = [
                "current" if i == len(frames) - 1 else "history"
                for i in range(len(frames))
            ]
            frame_entries = save_frame_set(
                self.debug_dir, "rollout", frames, labels=labels, ages=ages)
            self._debug_frames = frame_entries
        duration = max(0.0, time.time() - self.started_at)
        stats = self.tracker.stats
        snapshot = {
            "time": time.time(),
            "elapsed": duration,
            "transitions": self.total_transitions,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "hp_lost": stats["hp_lost"],
            "kills": stats["kills"],
            "clean_kills": stats["clean_kills"],
            "pickups": stats["pickups"],
            "pickup_attempts": stats["pickup_attempts"],
            "occluded_steps": self.occluded_steps,
        }
        self._debug_history.append(snapshot)
        if len(self._debug_history) > 600:
            self._debug_history = self._debug_history[-600:]
        fields = {
            "input": input_payload(
                self.model, self.config,
                history_frames=self.history_frames,
                measured_interval=self._history_interval_mean(),
                interval_note=(
                    "measured between consecutive motion-history frames; "
                    "action_interval is the minimum key-hold time"
                ),
            ),
            "frames": self._debug_frames,
            "history": list(self._debug_history),
            "transitions": self.total_transitions,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "last_reward": self.last_reward,
            "last_reward_parts": dict(self.last_reward_parts),
            "tracker": dict(stats),
            "rates": {
                "wall_seconds": duration,
                "transitions_per_second": (
                    self.total_transitions / duration if duration > 0 else 0.0),
                "kills_per_minute": (
                    stats["kills"] * 60.0 / duration if duration > 0 else 0.0),
            },
        }
        if final:
            self.status_writer.finish(**fields)
        else:
            self.status_writer.update(**fields)

    @property
    def has_pending(self) -> bool:
        return self.pending is not None

    def _capture_interval_history(self, player: tuple[float, float]
                                  ) -> tuple[list[Any], list[float]] | None:
        """Capture a short, evenly spaced history inside the game window.

        The first frame is taken immediately and the last frame becomes the
        policy's current observation.  This is deliberately a system-side
        sampling decision: the model still receives only past/current frames
        and outputs only its next action.
        """
        if self.history_frames <= 1 or self.config.history_interval <= 0:
            return None
        capture = getattr(self.io, "capture", None)
        if capture is None:
            return None
        frames: list[Any] = []
        timestamps: list[float] = []
        start = time.monotonic()
        for index in range(self.history_frames):
            if index:
                target = start + index * float(self.config.history_interval)
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            try:
                try:
                    frame = capture(focus=False)
                except TypeError:
                    frame = capture()
                center = player
                if self.player_locator is not None:
                    try:
                        located = self.player_locator(np.asarray(frame))
                    except Exception:
                        located = None
                    if located is not None:
                        center = located
                image = extract_local_crop(frame, center, self.config)
            except Exception:
                return None
            frames.append(image)
            timestamps.append(time.time())
            self._last_capture_frame = frame
        if len(frames) != self.history_frames:
            return None
        return frames, timestamps

    def choose_action(self, frame: Any, obs: Any, *,
                      targets_in_range: int = 0,
                      player_xy: tuple[float, float] | None = None,
                      player_visible: bool = True) -> RlDecision | None:
        """Choose an action from the local view.

        ``player_xy`` is a controller-localization fallback used when the
        nameplate is temporarily occluded.  It only centers the crop; the
        policy still chooses every action from the image.
        """
        player = getattr(obs, "player", None)
        if player is None:
            player = player_xy
        if player is None:
            return None
        if self.pending is not None:
            raise RuntimeError("RL choose_action called while another action is pending")
        local = make_rl_observation(
            frame,
            hp=getattr(obs, "hp", 0),
            mp=getattr(obs, "mp", 0),
            exp=getattr(obs, "exp", 0.0),
            player=player,
            prev_action=self.prev_action,
            n_actions=N_ACTIONS,
            config=self.config,
        )
        fast_history = self._capture_interval_history(player)
        if fast_history is not None:
            raw_frames, raw_times = fast_history
            self._history_images.clear()
            self._history_images.extend(raw_frames)
            self._history_times.clear()
            self._history_times.extend(raw_times)
            for index in range(1, len(raw_times)):
                delta = max(0.0, raw_times[index] - raw_times[index - 1])
                if 0.0 < delta < 30.0:
                    self._history_deltas.append(delta)
            model_image = stack_history_frames(
                raw_frames, self.history_frames)
        elif self.history_frames > 1:
            if self._history_times:
                delta = max(0.0, float(local.timestamp) - self._history_times[-1])
                if 0.0 < delta < 30.0:
                    self._history_deltas.append(delta)
            self._history_images.append(local.image)
            self._history_times.append(float(local.timestamp))
            model_image = stack_history_frames(
                list(self._history_images), self.history_frames)
        else:
            self._history_images.clear()
            self._history_times.clear()
            self._history_images.append(local.image)
            self._history_times.append(float(local.timestamp))
            model_image = local.image
        image_tensor = image_to_tensor(model_image)
        aux_tensor = aux_to_tensor(local.aux)
        action_id, logprob, value = self.model.act(
            image_tensor, aux_tensor, deterministic=self.deterministic)
        name = ACTION_NAMES[action_id]
        reassessed_targets = int(targets_in_range)
        face_direction = 0
        targets_reassessed = False
        if (fast_history is not None and self.target_analyzer is not None
                and self._last_capture_frame is not None):
            try:
                analysed = self.target_analyzer(self._last_capture_frame, name)
            except Exception:
                analysed = None
            if analysed is not None:
                try:
                    reassessed_targets = int(analysed[0])
                    face_direction = int(analysed[1])
                    targets_reassessed = True
                except (TypeError, ValueError, IndexError):
                    pass
        self.total_action_steps += 1
        if not player_visible:
            self.occluded_steps += 1
        self.pending = {
            "image": model_image,
            "aux": local.aux,
            "action": int(action_id),
            "name": name,
            "logprob": float(logprob),
            "value": float(value),
            "hp": int(getattr(obs, "hp", 0)),
            "mp": int(getattr(obs, "mp", 0)),
            "exp": float(getattr(obs, "exp", 0.0)),
            "dot": getattr(obs, "dot", None),
            "targets_in_range": int(reassessed_targets),
            "occluded": not bool(player_visible),
            "chosen_at": time.time(),
        }
        self.prev_action = int(action_id)
        return RlDecision(
            action_id=int(action_id), name=name,
            logprob=float(logprob), value=float(value),
            targets_in_range=int(reassessed_targets),
            face_direction=int(face_direction),
            targets_reassessed=bool(targets_reassessed),
        )

    def begin_step(self, obs: Any, now: float, *,
                   pickups: int = 0) -> float | None:
        """Close the pending RL transition with the current observation."""
        if self.pending is None:
            return None
        pending = self.pending
        self.pending = None
        previous = SimpleNamespace(
            hp=pending["hp"], mp=pending["mp"], exp=pending["exp"])
        dt = max(0.0, float(now) - pending["chosen_at"])
        moved = 0.0
        previous_dot = pending.get("dot")
        current_dot = getattr(obs, "dot", None)
        if previous_dot is not None and current_dot is not None:
            try:
                moved = math.hypot(
                    float(current_dot[0]) - float(previous_dot[0]),
                    float(current_dot[1]) - float(previous_dot[1]))
            except (TypeError, ValueError, IndexError):
                moved = 0.0
        reward = self.tracker.step(
            previous, obs, dt,
            action_name=pending["name"],
            targets_in_range=pending["targets_in_range"],
            moved_distance=moved,
            now=float(now),
            pickups=int(pickups),
            occluded=bool(pending.get("occluded", False)),
        )
        self.completed = {
            "image": pending["image"],
            "aux": pending["aux"],
            "action": pending["action"],
            "logprob": pending["logprob"],
            "value": pending["value"],
            "reward": float(reward),
        }
        self.total_reward += reward
        self.last_reward = float(reward)
        self.last_reward_parts = dict(self.tracker.last_breakdown)
        return reward

    def _append(self, done: bool) -> None:
        if self.completed is None:
            return
        item = self.completed
        self.completed = None
        if self.recorder is not None:
            self.recorder.add(
                item["image"], item["aux"], item["action"], item["reward"], done,
                logprob=item["logprob"], value=item["value"],
            )
        self.total_transitions += 1
        self._episode_transitions += 1
        if self.total_transitions - self._last_logged >= 100:
            self._last_logged = self.total_transitions
            stats = self.tracker.stats
            parts = self.last_reward_parts
            self.log_callback(
                "RL %s steps=%d reward=%.3f parts(no_kill=%.3f clean=%.3f "
                "engage=%.3f pickup=%.3f whiff=%.3f) kills=%d clean_kills=%d "
                "hp_lost=%.1f whiff_steps=%d pickups=%d pickup_attempts=%d "
                "occluded_pickup_attempts=%d"
                % (self.mode, self.total_transitions, self.last_reward,
                   parts.get("no_kill_penalty", 0.0),
                   parts.get("clean_kill_bonus", 0.0),
                   parts.get("engage_bonus", 0.0),
                   parts.get("pickup_bonus", 0.0),
                   parts.get("whiff_penalty", 0.0),
                   stats["kills"], stats["clean_kills"],
                   stats["hp_lost"], stats["whiff_steps"], stats["pickups"],
                   stats["pickup_attempts"],
                   stats["occlusion_pickup_attempts"])
            )
        if self.status_writer is not None:
            if (self.total_transitions == 1
                    or self.total_transitions - self._last_debug_transition >= 25):
                self._last_debug_transition = self.total_transitions
                try:
                    self._publish_debug()
                except Exception as exc:
                    self.log_callback(
                        "RL debug status failed: %s: %s"
                        % (type(exc).__name__, exc))
                    self.status_writer = None

    def continue_episode(self) -> None:
        """Record the last transition as non-terminal before a new RL action."""
        self._append(done=False)

    def end_episode(self) -> None:
        """Finish the current RL episode and release every RL-held key."""
        self._append(done=True)
        # A pending action has no next observation; it cannot be used as a
        # training transition.  Drop it and make sure its keys are released.
        self.pending = None
        self.completed = None
        self.key_controller.release_all()
        self.prev_action = 0
        self._history_images.clear()
        self._history_times.clear()
        if self._episode_transitions > 0:
            self.episodes += 1
        self._episode_transitions = 0

    def apply_current_action(self) -> None:
        if self.pending is None:
            raise RuntimeError("no RL action is pending")
        self.key_controller.apply(self.pending["action"])
        time.sleep(max(0.0, float(self.config.action_interval)))

    def face_direction(self, direction: int) -> None:
        """Controller assist: release combat keys and turn to a target side.

        This is not an RL action.  It is used only when the selected attack
        target lies on the opposite side, so the policy remains responsible
        for attack/movement decisions while the game receives the facing step.
        """
        if int(direction) == 0:
            return
        self.key_controller.release_all()
        key = "left" if int(direction) < 0 else "right"
        self.io.tap(key, 0.045, 0.03)

    def release(self) -> None:
        self.key_controller.release_all()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.status_writer is not None:
            try:
                self._publish_debug(final=True)
            except Exception as exc:
                self.log_callback(
                    "RL debug final status failed: %s: %s"
                    % (type(exc).__name__, exc))
        self.end_episode()
        self.release()
        ended_at = time.time()
        duration = max(0.0, ended_at - self.started_at)
        stats = self.tracker.stats
        rates = {
            "wall_seconds": duration,
            "transitions_per_second": (
                self.total_transitions / duration if duration > 0 else 0.0),
            "kills_per_minute": (
                stats["kills"] * 60.0 / duration if duration > 0 else 0.0),
            "clean_kills_per_minute": (
                stats["clean_kills"] * 60.0 / duration if duration > 0 else 0.0),
            "pickups_per_minute": (
                stats["pickups"] * 60.0 / duration if duration > 0 else 0.0),
        }
        summary = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "mode": self.mode,
            "checkpoint_mode": self.checkpoint_mode,
            "policy_path": str(self.policy_path),
            "input_height": self.model.input_height,
            "input_width": self.model.input_width,
            "input_channels": self.input_channels,
            "history_frames": self.history_frames,
            "history_tier": history_tier(self.history_frames),
            "history_interval_target_seconds": self.config.history_interval,
            "history_sampling": (
                "interval" if self.history_frames > 1
                and self.config.history_interval > 0 else "decision"),
            "history_interval_seconds": self._history_interval_mean(),
            "history_interval_note": (
                "mean time between consecutive motion-history frames; "
                "action_interval is the minimum key-hold time"
            ),
            "crop_width": self.config.crop_width,
            "crop_height": self.config.crop_height,
            "player_y_offset": self.config.player_y_offset,
            "action_interval": self.config.action_interval,
            "deterministic": self.deterministic,
            "transitions": self.total_transitions,
            "episodes": self.episodes,
            "occluded_steps": self.occluded_steps,
            "total_action_steps": self.total_action_steps,
            "total_reward": self.total_reward,
            "started_at": datetime.fromtimestamp(self.started_at).isoformat(
                timespec="seconds"),
            "ended_at": datetime.fromtimestamp(ended_at).isoformat(
                timespec="seconds"),
            "rates": rates,
            "reward_weights": asdict(self.tracker.weights),
            "tracker": dict(stats),
        }
        if self.recorder is not None:
            try:
                self.recorder.flush(done=False)
            except Exception as exc:
                self.log_callback(f"RL recorder flush failed: {type(exc).__name__}: {exc}")
            if self.record_dir is not None:
                try:
                    path = self.record_dir / (
                        "summary_%s.json" % datetime.now().strftime("%Y%m%d_%H%M%S"))
                    path.write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    self.log_callback(f"RL session summary written: {path}")
                except Exception as exc:
                    self.log_callback(f"RL summary write failed: {type(exc).__name__}: {exc}")
        self.log_callback(
            "RL session closed: mode=%s transitions=%d episodes=%d total_reward=%.2f "
            "kills=%d clean_kills=%d hp_lost=%.1f no_kill_penalty=%.2f "
            "whiff_steps=%d whiff_penalty=%.2f pickups=%d pickup_attempts=%d "
            "occluded_steps=%d"
            % (self.mode, self.total_transitions, self.episodes, self.total_reward,
               self.tracker.stats["kills"], self.tracker.stats["clean_kills"],
               self.tracker.stats["hp_lost"],
               self.tracker.stats["no_kill_penalty_total"],
               self.tracker.stats["whiff_steps"],
               self.tracker.stats["whiff_penalty_total"],
               self.tracker.stats["pickups"],
               self.tracker.stats["pickup_attempts"],
               self.occluded_steps)
        )
