"""Player-centered local image observation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from time import time
from typing import Any

import cv2
import numpy as np

from bot.rl.config import DEFAULT_RL_CONFIG, RlConfig


@dataclass
class RlObservation:
    """One local observation plus the small amount of non-visual player state."""

    image: np.ndarray       # uint8 (input_height, input_width, 3)
    aux: np.ndarray         # float32 (2 + n_actions,)
    hp: int
    mp: int
    exp: float
    player: tuple[float, float] | None
    timestamp: float = 0.0


def _as_rgb_array(frame: Any) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 1:
        raise ValueError("frame must be a 2-D or 3-D image")
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def crop_rect(player_xy: tuple[float, float], frame_shape: tuple[int, ...],
              config: RlConfig = DEFAULT_RL_CONFIG) -> tuple[int, int, int, int]:
    """Return the native-pixel patch rectangle centered on the player."""
    cx = float(player_xy[0])
    cy = float(player_xy[1]) + config.player_y_offset
    left = int(round(cx - config.crop_width / 2.0))
    top = int(round(cy - config.crop_height / 2.0))
    return left, top, config.crop_width, config.crop_height


def extract_local_crop(frame: Any, player_xy: tuple[float, float] | None,
                       config: RlConfig = DEFAULT_RL_CONFIG) -> np.ndarray:
    """Crop around the player and downsample to the network input size.

    Pixels outside the captured frame are filled with black so the player
    stays centered even near a map edge.  The returned array is uint8 RGB in
    ``(input_height, input_width, 3)`` layout.
    """
    if player_xy is None:
        raise ValueError("player position is required for a local crop")
    arr = _as_rgb_array(frame)
    left, top, width, height = crop_rect(player_xy, arr.shape, config)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    sx0 = max(0, left)
    sy0 = max(0, top)
    sx1 = min(arr.shape[1], left + width)
    sy1 = min(arr.shape[0], top + height)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = arr[sy0:sy1, sx0:sx1]
    resized = cv2.resize(
        canvas, (config.input_width, config.input_height),
        interpolation=cv2.INTER_AREA,
    )
    return resized.astype(np.uint8, copy=False)


def encode_aux(hp: int, mp: int, prev_action: int,
               n_actions: int) -> np.ndarray:
    """Build ``[hp/100, mp/100, one_hot(previous_action)]``."""
    if prev_action < 0 or prev_action >= n_actions:
        raise ValueError("prev_action is outside the action range")
    aux = np.zeros(2 + n_actions, dtype=np.float32)
    aux[0] = float(np.clip(hp, 0, 100)) / 100.0
    aux[1] = float(np.clip(mp, 0, 100)) / 100.0
    aux[2 + prev_action] = 1.0
    return aux


def image_to_nchw(image: np.ndarray) -> np.ndarray:
    """Convert uint8 HWC to float32 NCHW in [0, 1] for PyTorch."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim != 3:
        raise ValueError("image must have three dimensions")
    return np.transpose(arr, (2, 0, 1))


def make_rl_observation(frame: Any, *, hp: int, mp: int, exp: float,
                        player: tuple[float, float] | None, prev_action: int,
                        n_actions: int,
                        config: RlConfig = DEFAULT_RL_CONFIG,
                        timestamp: float | None = None) -> RlObservation:
    image = extract_local_crop(frame, player, config)
    aux = encode_aux(hp, mp, prev_action, n_actions)
    return RlObservation(
        image=image, aux=aux, hp=int(hp), mp=int(mp), exp=float(exp),
        player=player, timestamp=time() if timestamp is None else timestamp,
    )
