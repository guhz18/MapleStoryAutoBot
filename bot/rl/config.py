"""Configuration for the local-vision RL combat backend."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RlConfig:
    """Sizes and timing for the player-centered local observation.

    Defaults are tuned for the tested 2049x1152 client.  A 640x480 patch around
    the character is reduced to 96x72 RGB pixels, which is roughly a 6.7x
    linear reduction and 44x fewer pixels than the full client capture.

    ``action_interval`` is the minimum action-key hold time.  The effective
    observation/decision cadence also includes observation, OCR and action
    play-back time; the live RL runtime measures that cadence separately for
    the motion-history/debug status.
    """

    crop_width: int = 640
    crop_height: int = 480
    input_width: int = 96
    input_height: int = 72
    player_y_offset: int = 70
    action_interval: float = 0.10
    history_interval: float = 0.10

    def __post_init__(self) -> None:
        for name in ("crop_width", "crop_height", "input_width", "input_height"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.player_y_offset, int):
            raise ValueError("player_y_offset must be an integer")
        if self.action_interval <= 0:
            raise ValueError("action_interval must be positive")
        if self.history_interval < 0:
            raise ValueError("history_interval must be non-negative")

    @property
    def input_size(self) -> tuple[int, int]:
        """Return ``(height, width)`` for the neural-network image tensor."""
        return self.input_height, self.input_width


DEFAULT_RL_CONFIG = RlConfig()
