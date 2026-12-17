"""Discrete low-level actions and a hold-aware keyboard controller."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ActionSpec:
    """A named low-level action.

    ``hold`` keys stay pressed until a later action releases them.  ``tap``
    keys are a one-shot press.  The combat policy deliberately contains only
    movement and the three attack types; potions, pickup, sitting, buffs,
    lie-detector handling and floor changes belong to the safety layer.
    """

    name: str
    hold: tuple[str, ...] = ()
    tap: tuple[str, ...] = ()


# Action 0 is "noop".  Movement uses real held keys.  The three attack types
# expose held and single-tap variants so the training runs can compare both
# keyboard styles.  The user's keybindings are resolved by bot.keybinds.BindingIO.
ACTION_SPECS: tuple[ActionSpec, ...] = (
    ActionSpec("noop"),
    ActionSpec("left", hold=("left",)),
    ActionSpec("right", hold=("right",)),
    ActionSpec("up", hold=("up",)),
    ActionSpec("down", hold=("down",)),
    ActionSpec("jump", tap=("jump",)),
    ActionSpec("normal_attack_hold", hold=("normal_attack",)),
    ActionSpec("normal_attack_tap", tap=("normal_attack",)),
    ActionSpec("strong_attack_hold", hold=("strong_attack",)),
    ActionSpec("strong_attack_tap", tap=("strong_attack",)),
    ActionSpec("group_attack_hold", hold=("group_attack",)),
    ActionSpec("group_attack_tap", tap=("group_attack",)),
)

ACTION_NAMES = tuple(spec.name for spec in ACTION_SPECS)
ACTION_INDEX = {name: i for i, name in enumerate(ACTION_NAMES)}
N_ACTIONS = len(ACTION_SPECS)


class KeyController:
    """Apply discrete actions while preserving keys across decision ticks."""

    def __init__(self, game_io: Any, *, tap_duration: float = 0.06,
                 sleep: Any = time.sleep):
        self.io = game_io
        self.tap_duration = float(tap_duration)
        self._sleep = sleep
        self._held: set[str] = set()

    @property
    def held_keys(self) -> frozenset[str]:
        return frozenset(self._held)

    def apply(self, action_id: int) -> None:
        spec = ACTION_SPECS[action_id]
        target = set(spec.hold)
        for key in sorted(self._held - target):
            self.io.key_up(key)
        for key in sorted(target - self._held):
            self.io.key_down(key)
        self._held = target
        for key in spec.tap:
            self.io.tap(key, self.tap_duration)

    def release_all(self) -> None:
        for key in sorted(self._held):
            self.io.key_up(key)
        self._held.clear()
