"""Small debug-only status writer and input-frame snapshots.

These files are for the local RL training dashboard.  Nothing here changes
the legacy bot or the RL decision path; writers are opt-in and store data
under the project's ``bot/rl_models/runtime`` area by default.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from bot.rl.config import RlConfig
from bot.rl.history import history_tier
from bot.rl.model import SmallActorCritic


def now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp.%d" % os.getpid())
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, target)
    return target


class StatusWriter:
    """Atomically publish one training/rollout status document."""

    def __init__(self, path: str | Path, *, kind: str, stage: str,
                 **fields: Any):
        self.path = Path(path)
        self.data: dict[str, Any] = {
            "kind": kind,
            "stage": stage,
            "status": "running",
            "started_at": now_iso(),
            "updated_at": now_iso(),
            "pid": os.getpid(),
        }
        self.data.update(fields)
        self.write()

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.write()

    def write(self) -> None:
        self.data["updated_at"] = now_iso()
        atomic_write_json(self.path, self.data)

    def finish(self, status: str = "done", **fields: Any) -> None:
        self.data.update(fields)
        self.data["status"] = status
        self.data["ended_at"] = now_iso()
        self.write()


def input_payload(model: SmallActorCritic, config: RlConfig, *,
                  history_frames: int | None = None,
                  measured_interval: float | None = None,
                  interval_note: str | None = None) -> dict[str, Any]:
    """Describe exactly what the policy consumes."""
    frames = int(model.history_frames if history_frames is None
                 else history_frames)
    payload: dict[str, Any] = {
        "crop_width": int(config.crop_width),
        "crop_height": int(config.crop_height),
        "player_y_offset": int(config.player_y_offset),
        "input_width": int(model.input_width),
        "input_height": int(model.input_height),
        "input_channels": int(model.input_channels),
        "history_frames": frames,
        "history_tier": history_tier(frames),
        "action_interval": float(config.action_interval),
        "history_interval_target_seconds": float(config.history_interval),
        "history_sampling": (
            "interval" if frames > 1 and config.history_interval > 0
            else "decision"),
    }
    if measured_interval is not None:
        payload["history_interval_seconds"] = float(measured_interval)
    if interval_note:
        payload["history_interval_note"] = interval_note
    return payload


def save_frame_set(debug_dir: str | Path, prefix: str,
                   frames: Sequence[np.ndarray], *,
                   labels: Sequence[str] | None = None,
                   ages: Sequence[float] | None = None) -> list[dict[str, Any]]:
    """Save RGB history/current frames and return dashboard frame entries."""
    root = Path(debug_dir)
    frame_dir = root / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] < 3:
            raise ValueError("dashboard frames must be HWC RGB")
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array[:, :, :3], mode="RGB")
        filename = "%s_%d.png" % (prefix, index)
        image.save(frame_dir / filename)
        entry: dict[str, Any] = {
            "label": str(labels[index]) if labels and index < len(labels)
            else str(index),
            "path": "frames/" + filename,
            "mtime": time.time(),
        }
        if ages is not None and index < len(ages):
            entry["age_seconds"] = float(ages[index])
        entries.append(entry)
    return entries


def frame_entries_from_sample(episode: Any, history_frames: int,
                              debug_dir: str | Path, prefix: str) -> list[dict[str, Any]]:
    """Take one current-view sample from a dataset episode for the dashboard."""
    images = np.asarray(episode.images, dtype=np.uint8)
    dones = np.asarray(episode.dones, dtype=bool)
    if images.ndim != 4 or images.shape[0] == 0:
        return []
    frames = int(history_frames)
    if images.shape[3] == 3 and frames > 1:
        from bot.rl.history import stack_episode_history, split_history_input

        stacked = stack_episode_history(images, dones, frames)
        raw = split_history_input(stacked[-1], frames)
    elif images.shape[3] == 3:
        raw = [images[-1]]
    elif images.shape[3] == 3 * frames:
        from bot.rl.history import split_history_input

        raw = split_history_input(images[-1], frames)
    else:
        return []
    labels: list[str] = []
    for offset in range(len(raw)):
        ago = float(len(raw) - 1 - offset)
        labels.append("current" if ago == 0 else "history step -%d" % int(ago))
    return save_frame_set(debug_dir, prefix, raw, labels=labels)
