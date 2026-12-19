"""Compact episode dataset storage for the RL combat backend."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from bot.rl.actions import ACTION_NAMES

DATASET_FORMAT = "msab-rl-episode-v1"


@dataclass
class Episode:
    images: np.ndarray          # uint8 (N, H, W, C); C=3 or 3*history_frames
    aux: np.ndarray             # float32 (N, A)
    actions: np.ndarray         # int64 (N,)
    rewards: np.ndarray         # float32 (N,)
    dones: np.ndarray           # bool (N,)
    logprobs: np.ndarray | None = None
    values: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.actions.shape[0])


def _metadata_to_json(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=False, sort_keys=True)


def save_episode(path: str | Path, episode: Episode) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".npz":
        target = target.with_suffix(target.suffix + ".npz" if target.suffix else ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "format": np.array(DATASET_FORMAT),
        "images": np.asarray(episode.images, dtype=np.uint8),
        "aux": np.asarray(episode.aux, dtype=np.float32),
        "actions": np.asarray(episode.actions, dtype=np.int64),
        "rewards": np.asarray(episode.rewards, dtype=np.float32),
        "dones": np.asarray(episode.dones, dtype=bool),
        "metadata": np.array(_metadata_to_json(episode.metadata)),
    }
    if episode.logprobs is not None:
        arrays["logprobs"] = np.asarray(episode.logprobs, dtype=np.float32)
    if episode.values is not None:
        arrays["values"] = np.asarray(episode.values, dtype=np.float32)
    np.savez_compressed(target, **arrays)
    return target


def load_episode(path: str | Path) -> Episode:
    with np.load(Path(path), allow_pickle=False) as data:
        fmt = str(data["format"].item()) if "format" in data else ""
        if fmt != DATASET_FORMAT:
            raise ValueError(f"unsupported RL dataset format: {fmt!r}")
        metadata = json.loads(str(data["metadata"].item()))
        images = np.asarray(data["images"], dtype=np.uint8)
        aux = np.asarray(data["aux"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.int64)
        rewards = np.asarray(data["rewards"], dtype=np.float32)
        dones = np.asarray(data["dones"], dtype=bool)
        logprobs = (
            np.asarray(data["logprobs"], dtype=np.float32)
            if "logprobs" in data else None
        )
        values = (
            np.asarray(data["values"], dtype=np.float32)
            if "values" in data else None
        )
    length = int(actions.shape[0])
    if images.ndim != 4 or images.shape[0] != length:
        raise ValueError("invalid episode image array")
    if aux.shape[0] != length or rewards.shape != (length,) or dones.shape != (length,):
        raise ValueError("episode arrays have mismatched lengths")
    names = metadata.get("action_names")
    if (names is not None and tuple(names) != tuple(ACTION_NAMES)):
        # Datasets recorded before compound actions have the old one-hot
        # prefix only.  Their action ids remain valid because the new rows
        # were appended; pad the one-hot vector with zeros for the new rows.
        if (len(names) < len(ACTION_NAMES)
                and tuple(ACTION_NAMES[:len(names)]) == tuple(names)
                and aux.shape[1] == 2 + len(names)):
            padded = np.zeros(
                (aux.shape[0], 2 + len(ACTION_NAMES)), dtype=np.float32)
            padded[:, :aux.shape[1]] = aux
            aux = padded
            metadata = dict(metadata)
            metadata["original_action_names"] = list(names)
            metadata["action_names"] = list(ACTION_NAMES)
    return Episode(images=images, aux=aux, actions=actions, rewards=rewards,
                   dones=dones, logprobs=logprobs, values=values,
                   metadata=metadata)


_EPISODE_RE = re.compile(r"episode_(\d+)\.npz$")


def iter_episode_paths(directory: str | Path) -> Iterator[Path]:
    root = Path(directory)
    if not root.exists():
        return
    paths = sorted(
        (p for p in root.iterdir() if p.is_file() and _EPISODE_RE.search(p.name)),
        key=lambda p: int(_EPISODE_RE.search(p.name).group(1)),  # type: ignore[union-attr]
    )
    yield from paths


def load_episodes(directories: list[str | Path]) -> list[Episode]:
    """Load every episode under one or more directories in stable order."""
    episodes: list[Episode] = []
    for directory in directories:
        for path in iter_episode_paths(directory):
            episodes.append(load_episode(path))
    return episodes


class RolloutRecorder:
    """Accumulate transitions and flush chunks as numbered episode files."""

    def __init__(self, directory: str | Path, *, max_steps: int = 512,
                 metadata: dict[str, Any] | None = None):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.directory = Path(directory)
        self.max_steps = int(max_steps)
        self.metadata = dict(metadata or {})
        self.directory.mkdir(parents=True, exist_ok=True)
        self._next_index = 1
        while (self.directory / f"episode_{self._next_index:06d}.npz").exists():
            self._next_index += 1
        self._images: list[np.ndarray] = []
        self._aux: list[np.ndarray] = []
        self._actions: list[int] = []
        self._rewards: list[float] = []
        self._dones: list[bool] = []
        self._logprobs: list[float] = []
        self._values: list[float] = []
        self._state: dict[str, Any] = {}

    @property
    def pending(self) -> int:
        return len(self._actions)

    def add(self, image: np.ndarray, aux: np.ndarray, action: int,
            reward: float, done: bool, *, logprob: float | None = None,
            value: float | None = None) -> None:
        self._images.append(np.asarray(image, dtype=np.uint8).copy())
        self._aux.append(np.asarray(aux, dtype=np.float32).copy())
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._dones.append(bool(done))
        if logprob is not None:
            self._logprobs.append(float(logprob))
        if value is not None:
            self._values.append(float(value))
        if self.pending >= self.max_steps:
            self.flush(done=True)

    def flush(self, *, done: bool = False) -> Path | None:
        if not self._actions:
            return None
        images = np.stack(self._images, axis=0)
        aux = np.stack(self._aux, axis=0)
        actions = np.asarray(self._actions, dtype=np.int64)
        rewards = np.asarray(self._rewards, dtype=np.float32)
        dones = np.asarray(self._dones, dtype=bool)
        if done:
            dones[-1] = True
        metadata = dict(self.metadata)
        metadata["format"] = DATASET_FORMAT
        episode = Episode(
            images=images, aux=aux, actions=actions, rewards=rewards,
            dones=dones,
            logprobs=np.asarray(self._logprobs, dtype=np.float32)
            if len(self._logprobs) == len(actions) else None,
            values=np.asarray(self._values, dtype=np.float32)
            if len(self._values) == len(actions) else None,
            metadata=metadata,
        )
        path = self.directory / f"episode_{self._next_index:06d}.npz"
        save_episode(path, episode)
        self._next_index += 1
        self._images.clear()
        self._aux.clear()
        self._actions.clear()
        self._rewards.clear()
        self._dones.clear()
        self._logprobs.clear()
        self._values.clear()
        return path
