"""Record legacy-policy decisions as a local-image warm-start dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from bot.rl.actions import ACTION_INDEX, ACTION_NAMES, N_ACTIONS
from bot.rl.config import DEFAULT_RL_CONFIG, RlConfig
from bot.rl.data import RolloutRecorder
from bot.rl.legacy_map import map_legacy_action
from bot.rl.observation import make_rl_observation


class RlExpertRecorder:
    """Record player-centered crops and legacy action labels for BC warm-start."""

    def __init__(self, directory: str | Path, *,
                 config: RlConfig = DEFAULT_RL_CONFIG,
                 attack_hold: bool = True,
                 hold_skills: bool = True,
                 log: Callable[[str], None] = print,
                 max_steps: int = 1024):
        self.directory = Path(directory)
        self.config = config
        self.attack_hold = bool(attack_hold)
        self.hold_skills = bool(hold_skills)
        self.log = log
        self._prev_action = ACTION_INDEX["noop"]
        self._recorded = 0
        self._skipped = 0
        self._last_logged = 0
        self._closed = False
        self._recorder = RolloutRecorder(
            self.directory,
            max_steps=max_steps,
            metadata={
                "source": "expert",
                "input_height": config.input_height,
                "input_width": config.input_width,
                "crop_width": config.crop_width,
                "crop_height": config.crop_height,
                "player_y_offset": config.player_y_offset,
                "action_interval": config.action_interval,
                "action_names": list(ACTION_NAMES),
                "note": "legacy high-level actions mapped to low-level RL labels",
            },
        )

    @property
    def recorded(self) -> int:
        return self._recorded

    @property
    def skipped(self) -> int:
        return self._skipped

    def record(self, frame: Any, obs: Any, action: Any) -> bool:
        player = getattr(obs, "player", None)
        if player is None:
            self._skipped += 1
            return False
        action_id = map_legacy_action(
            action, attack_hold=self.attack_hold, hold_skills=self.hold_skills)
        if action_id is None:
            self._skipped += 1
            return False
        local = make_rl_observation(
            frame,
            hp=getattr(obs, "hp", 0),
            mp=getattr(obs, "mp", 0),
            exp=getattr(obs, "exp", 0.0),
            player=player,
            prev_action=self._prev_action,
            n_actions=N_ACTIONS,
            config=self.config,
        )
        self._recorder.add(local.image, local.aux, action_id, 0.0, False)
        self._prev_action = action_id
        self._recorded += 1
        if self._recorded - self._last_logged >= 200:
            self._last_logged = self._recorded
            self.log("RL expert dataset: %d recorded, %d skipped"
                     % (self._recorded, self._skipped))
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._recorder.flush(done=False)
        self.log("RL expert dataset closed: %d recorded, %d skipped"
                 % (self._recorded, self._skipped))
