"""Map legacy high-level actions to the low-level RL action set."""
from __future__ import annotations

from typing import Any

from bot.rl.actions import ACTION_INDEX


def map_legacy_action(action: Any, *, attack_hold: bool = True,
                      hold_skills: bool = True) -> int | None:
    """Return an RL action id for a legacy controller action, or ``None``.

    The legacy policy has no facing component for attacks/skills.  The RL
    policy learns facing through the movement actions; this mapping is only a
    warm-start label for the expert dataset.  Old pickup actions are mapped
    to the burst variant because the legacy controller picked up with a short
    Z burst.  Other safety actions (drop/buff/potion/sit) map to ``None``.
    """
    kind = str(getattr(action, "kind", ""))
    direction = int(getattr(action, "direction", 0) or 0)
    if kind == "attack":
        return ACTION_INDEX[
            "normal_attack_hold" if attack_hold else "normal_attack_tap"]
    if kind == "skill_x":
        return ACTION_INDEX[
            "strong_attack_hold" if hold_skills else "strong_attack_tap"]
    if kind == "skill_c":
        return ACTION_INDEX[
            "group_attack_hold" if hold_skills else "group_attack_tap"]
    if kind in ("approach", "patrol", "evade"):
        return ACTION_INDEX["left" if direction < 0 else "right"]
    if kind == "jump":
        return ACTION_INDEX["jump"]
    if kind == "up":
        return ACTION_INDEX["up"]
    if kind == "down":
        return ACTION_INDEX["down"]
    if kind == "pickup":
        return ACTION_INDEX["pickup_burst"]
    return None
