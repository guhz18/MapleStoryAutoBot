"""Discrete low-level actions and a hold-aware keyboard controller."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ActionSpec:
    """A named low-level action.

    ``hold`` keys stay pressed until a later action releases them.  ``tap``
    keys are a one-shot press; ``taps`` repeats that press with ``tap_gap``
    seconds between presses.  The combat policy outputs movement, attacks
    and pickup (single and burst).  Potions, sitting, buffs, lie-detector
    handling and floor changes remain safety-layer responsibilities.

    Compound actions add a timed second phase: ``post_hold`` keys are pressed
    after the base taps (and optional ``post_delay``), then kept held.  This is
    how a jump can become jump+Up for a rope grab or jump+attack for a moving
    jump slash.  ``post_min_hold`` keeps that second phase alive long enough
    for the client to register the grab/attack before the next decision.
    ``preserve_holds`` lets a tap (notably pickup) happen without releasing
    the movement keys held by the preceding action.
    """

    name: str
    hold: tuple[str, ...] = ()
    tap: tuple[str, ...] = ()
    taps: int = 1
    tap_gap: float = 0.0
    post_hold: tuple[str, ...] = ()
    post_delay: float = 0.0
    post_min_hold: float = 0.0
    preserve_holds: bool = False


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
    ActionSpec("pickup", tap=("pickup",)),
    ActionSpec("pickup_burst", tap=("pickup",), taps=6, tap_gap=0.075),
    # Compound inputs a skilled player uses instead of one-key-at-a-time
    # decisions.  They are deliberate low-level macros: the policy still
    # chooses when to use each one and discovers the timing from rewards.
    ActionSpec("left_jump", hold=("left",), tap=("jump",)),
    ActionSpec("right_jump", hold=("right",), tap=("jump",)),
    ActionSpec("jump_up", tap=("jump",), post_hold=("up",),
               post_delay=0.06, post_min_hold=0.26),
    ActionSpec("left_jump_up", hold=("left",), tap=("jump",),
               post_hold=("up",), post_delay=0.06, post_min_hold=0.26),
    ActionSpec("right_jump_up", hold=("right",), tap=("jump",),
               post_hold=("up",), post_delay=0.06, post_min_hold=0.26),
    ActionSpec("left_jump_normal_attack", hold=("left",), tap=("jump",),
               post_hold=("normal_attack",), post_delay=0.08),
    ActionSpec("right_jump_normal_attack", hold=("right",), tap=("jump",),
               post_hold=("normal_attack",), post_delay=0.08),
    ActionSpec("left_jump_strong_attack", hold=("left",), tap=("jump",),
               post_hold=("strong_attack",), post_delay=0.08),
    ActionSpec("right_jump_strong_attack", hold=("right",), tap=("jump",),
               post_hold=("strong_attack",), post_delay=0.08),
    ActionSpec("left_jump_group_attack", hold=("left",), tap=("jump",),
               post_hold=("group_attack",), post_delay=0.08),
    ActionSpec("right_jump_group_attack", hold=("right",), tap=("jump",),
               post_hold=("group_attack",), post_delay=0.08),
    # Z can be pressed while any previously held movement state continues;
    # unlike the legacy pickup actions this one does not release Left/Right.
    ActionSpec("pickup_while_moving", tap=("pickup",), preserve_holds=True),
    ActionSpec("pickup_burst_while_moving", tap=("pickup",),
               taps=6, tap_gap=0.075, preserve_holds=True),
)

ACTION_NAMES = tuple(spec.name for spec in ACTION_SPECS)
ACTION_INDEX = {name: i for i, name in enumerate(ACTION_NAMES)}
N_ACTIONS = len(ACTION_SPECS)


# Older action heads only knew these rows.  Used when warm-starting a
# pre-combo checkpoint: the old rows are preserved and every new combo row is
# initialized from the average of its component actions.
ACTION_PRIOR_BASES = {
    "left_jump": ("left", "jump"),
    "right_jump": ("right", "jump"),
    "jump_up": ("jump", "up"),
    "left_jump_up": ("left", "jump", "up"),
    "right_jump_up": ("right", "jump", "up"),
    "left_jump_normal_attack": ("left", "jump", "normal_attack_hold"),
    "right_jump_normal_attack": ("right", "jump", "normal_attack_hold"),
    "left_jump_strong_attack": ("left", "jump", "strong_attack_hold"),
    "right_jump_strong_attack": ("right", "jump", "strong_attack_hold"),
    "left_jump_group_attack": ("left", "jump", "group_attack_hold"),
    "right_jump_group_attack": ("right", "jump", "group_attack_hold"),
    "pickup_while_moving": ("pickup",),
    "pickup_burst_while_moving": ("pickup_burst",),
}

ATTACK_KEYS = frozenset(("normal_attack", "strong_attack", "group_attack"))


def is_attack_action(name: str) -> bool:
    """True for base attacks and directional jump-attack macros."""
    index = ACTION_INDEX.get(name)
    if index is None:
        return False
    spec = ACTION_SPECS[index]
    return bool(ATTACK_KEYS.intersection(spec.hold + spec.tap + spec.post_hold))


def is_pickup_action(name: str) -> bool:
    """True for pickup actions, including the hold-preserving variants."""
    index = ACTION_INDEX.get(name)
    if index is None:
        return False
    spec = ACTION_SPECS[index]
    return "pickup" in spec.tap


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
        if spec.preserve_holds:
            target = set(self._held) | set(spec.hold)
        else:
            target = set(spec.hold)
            for key in sorted(self._held - target):
                self.io.key_up(key)
        for key in sorted(target - self._held):
            self.io.key_down(key)
        self._held = target
        for key in spec.tap:
            for index in range(max(1, int(spec.taps))):
                self.io.tap(key, self.tap_duration)
                if spec.tap_gap > 0.0 and index + 1 < max(1, int(spec.taps)):
                    self._sleep(spec.tap_gap)
        if spec.post_hold:
            if spec.post_delay > 0.0:
                self._sleep(spec.post_delay)
            for key in spec.post_hold:
                if key not in self._held:
                    self.io.key_down(key)
                    self._held.add(key)
            if spec.post_min_hold > 0.0:
                self._sleep(spec.post_min_hold)

    def release_all(self) -> None:
        for key in sorted(self._held):
            self.io.key_up(key)
        self._held.clear()
