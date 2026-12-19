"""Fixed-window visual-history helpers for the RL local-view policy.

The existing policy consumes one 96x72 RGB frame.  Higher tiers consume the
same frame plus previous decision frames as extra input channels.  History is
always built from *past* observations: the model never receives a future
image, and the history spacing/action timing remain system choices rather
than model outputs.

Frame order is oldest -> newest, each RGB frame contributing three channels,
so a two-frame tier has six input channels.
"""
from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np


TIER_SINGLE = "single"
TIER_MOTION = "motion"


def history_tier(history_frames: int) -> str:
    """Return the checkpoint-facing tier name for a frame count."""
    return TIER_SINGLE if int(history_frames) <= 1 else TIER_MOTION


def history_input_channels(history_frames: int) -> int:
    frames = max(1, int(history_frames))
    return 3 * frames


def _validate(history_frames: int) -> int:
    frames = int(history_frames)
    if frames < 1:
        raise ValueError("history_frames must be at least 1")
    return frames


def stack_history_frames(frames: Sequence[np.ndarray],
                         history_frames: int) -> np.ndarray:
    """Stack the newest available RGB frames, padding the oldest slot.

    ``frames`` is chronological.  Only the newest ``history_frames`` entries
    are used.  Missing older frames are filled by repeating the oldest
    available frame, which matches the padding used for training episodes at
    their first step.
    """
    count = _validate(history_frames)
    images = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    if not images:
        raise ValueError("at least one history frame is required")
    if any(image.ndim != 3 or image.shape[2] < 3 for image in images):
        raise ValueError("history frames must be HWC RGB images")
    images = [image[:, :, :3] for image in images if image.shape[0] > 0]
    if not images:
        raise ValueError("history frames must be non-empty")
    shape = images[0].shape
    if any(image.shape != shape for image in images):
        raise ValueError("all history frames must have the same shape")
    selected = images[-count:]
    while len(selected) < count:
        selected.insert(0, selected[0])
    return np.concatenate(selected, axis=2)


def stack_episode_history(images: np.ndarray, dones: np.ndarray,
                          history_frames: int) -> np.ndarray:
    """Build a fixed-window input stack for every transition in episodes.

    ``images`` must be current single RGB frames ``(N, H, W, 3)``.  Every
    completed episode (``dones[t] == True``) resets the history for the next
    row.  This mirrors :meth:`RlCombatSession.choose_action`.
    """
    count = _validate(history_frames)
    array = np.asarray(images, dtype=np.uint8)
    done_array = np.asarray(dones, dtype=bool)
    if array.ndim != 4 or array.shape[3] != 3:
        raise ValueError("episode images must be (N, H, W, 3)")
    if done_array.shape != (array.shape[0],):
        raise ValueError("dones must contain one flag per transition")
    if count == 1:
        return array.copy()

    output = np.empty((array.shape[0], array.shape[1], array.shape[2],
                       3 * count), dtype=np.uint8)
    recent: deque[np.ndarray] = deque(maxlen=count)
    for index in range(array.shape[0]):
        if index > 0 and bool(done_array[index - 1]):
            recent.clear()
        recent.append(array[index])
        output[index] = stack_history_frames(list(recent), count)
    return output


def split_history_input(image: np.ndarray,
                        history_frames: int) -> list[np.ndarray]:
    """Split a stacked input back into chronological RGB frames for display."""
    count = _validate(history_frames)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 * count:
        raise ValueError(
            "stacked image must have 3 * history_frames channels for its tier")
    return [array[:, :, offset * 3:(offset + 1) * 3]
            for offset in range(count)]
