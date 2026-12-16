"""Tiny decision model for the live MapleStory controller.

This is intentionally a small, fast, inspectable policy rather than a large
neural network: a handful of hand-shaped features produce candidate actions,
each candidate gets a score, and the highest-scoring action is executed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from bot.tuning import DEFAULT_TUNING


FULL_REST_HP = 100
FULL_REST_MP = 100


@dataclass
class Action:
    kind: str
    direction: int = 0
    reason: str = ""
    score: float = 0.0
    target: dict | None = None
    duration: float = 0.0
    candidates: list[tuple[str, float]] = field(default_factory=list)


class ActionModel:
    def __init__(self):
        self.attack_range = 155.0
        self.desired_range = 115.0
        self.same_floor_lo = -155.0
        self.same_floor_hi = -88.0
        self.hp_potion_threshold = int(DEFAULT_TUNING["hp_potion"])
        self.hp_rest_threshold = 65
        self.hp_resume_threshold = 90
        self.safe_rest_gap = 280.0
        self.critical_hp = 25
        # Do not sprint across the whole platform for far-away monsters; there
        # are usually closer targets and the long chases cost more DPS than
        # they gain.  Nearby monsters continue to walk into range.
        self.max_chase = 300.0
        # Skill/mana parameters.  Skill costs were measured in-game:
        # X (Power Strike) = 12 MP, C (Slash Blast) = 8 MP.
        self.mp_potion_threshold = int(DEFAULT_TUNING["mp_potion"])
        self.mp_skill_x_min = 8
        self.mp_skill_c_min = 8
        self.mp_skill_x_min_dry = 45
        self.mp_skill_c_min_dry = 22
        self.group_min_targets = 2

    def same_floor(self, obs, monsters: list[dict]) -> list[dict]:
        if not obs.player:
            return []
        py = obs.player[1]
        px = obs.player[0]
        out = []
        for m in monsters:
            dy = m["top"] - py
            if self.same_floor_lo <= dy <= self.same_floor_hi and 20 < m["x"] < 2020:
                item = dict(m)
                item["dx"] = m["x"] - px
                item["dist"] = abs(item["dx"])
                out.append(item)
        out.sort(key=lambda m: m["dist"])
        return out

    @staticmethod
    def _reachable(obs, target: dict | None, bounds: tuple[float, float], margin: float = 0.8) -> bool:
        if target is None:
            return False
        lo, hi = bounds
        if target["dx"] < 0 and obs.dot[0] <= lo + margin:
            return False
        if target["dx"] > 0 and obs.dot[0] >= hi - margin:
            return False
        return True

    def decide(
        self,
        obs,
        same: list[dict],
        bounds: tuple[float, float],
        *,
        sitting: bool,
        facing: int,
        dry: bool,
        last_hp: int,
        sit_since: float,
        sit_start_hp: int,
        now: float,
        stopped: bool = False,
        mp: float = 100.0,
        blue_dry: bool = False,
        skills_ready: bool = True,
        held_skill: str | None = None,
        skill_switch_allowed: bool = True,
        hp_potion_ready: bool = True,
        mp_potion_ready: bool = True,
        dry_rest: bool = False,
    ) -> Action:
        """Return the next action. All positional arguments are pixels."""
        if stopped:
            return Action("stop", reason="stop requested")
        if not obs.player:
            return Action("wait", reason="player nameplate not visible")
        px = obs.player[0]
        dot = obs.dot
        lo, hi = bounds
        closest = same[0] if same else None
        reachable = [m for m in same
                     if m["dist"] <= self.max_chase and self._reachable(obs, m, bounds)]
        reachable.sort(key=lambda m: m["dist"])
        rc = reachable[0] if reachable else None
        candidates: list[tuple[str, float]] = []
        meta: dict[str, tuple[int, dict | None, float]] = {}

        def add(kind, score, direction=0, target=None, duration=0.0):
            candidates.append((kind, score))
            meta[kind] = (direction, target, duration)

        if dry_rest:
            # On the safe bottom floor there are no same-floor monsters. Stay
            # seated until both gauges are full; do not break the rest with a
            # no-regeneration timer or a potion probe.
            if sitting:
                if obs.hp >= FULL_REST_HP and mp >= FULL_REST_MP:
                    return Action(
                        "stand",
                        reason="HP and MP fully recovered at safe rest floor",
                        score=900,
                    )
                return Action(
                    "wait",
                    reason="resting at bottom floor until full HP and MP",
                    score=400,
                )
            return Action("sit", reason="potions dry; resting at bottom floor", score=1600)

        if sitting:
            # Sitting is not a blind timer: a nearby monster or any damage
            # interrupts the rest and makes the character stand and respond.
            if obs.hp < last_hp:
                return Action("stand", reason="attacked while resting", score=1000)
            if closest is not None and closest["dist"] <= 180:
                return Action("stand", reason="monster approached while resting", score=1000)
            if obs.hp >= self.hp_resume_threshold:
                return Action("stand", reason="HP recovered", score=900)
            if now - sit_since > 12.0 and obs.hp <= sit_start_hp:
                return Action("stand", reason="no regeneration seen while sitting", score=500)
            return Action("wait", reason="sitting and regenerating HP", score=400)

        # Hard survival priority when potions are still available.
        if (not dry and obs.hp <= self.hp_potion_threshold and
                (hp_potion_ready or obs.hp <= self.critical_hp)):
            candidates.append(("drink_hp", 2000.0 - obs.hp))

        # When potions are gone, use a small amount of space to rest. If a
        # monster is still close, fight it first (but evade at critically low HP).
        if dry and obs.hp <= self.hp_rest_threshold:
            if closest is None or closest["dist"] > self.safe_rest_gap:
                candidates.append(("sit", 1600.0 - obs.hp + (100 - obs.hp) * 0.5))
            elif obs.hp <= self.critical_hp:
                # At critical HP with no potions, move away from the threat if
                # there is room; otherwise keep attacking to break contact.
                away = -1 if closest["dx"] < 0 else 1
                at_left = away < 0 and dot[0] <= lo + 0.9
                at_right = away > 0 and dot[0] >= hi - 0.9
                if at_left or at_right:
                    add("attack", 1700.0 + (self.attack_range - closest["dist"]),
                        direction=away, target=closest)
                else:
                    add("evade", 1750.0 + (self.safe_rest_gap - closest["dist"]) * 0.2,
                        direction=away, target=closest)
            else:
                # Fight the nearby threat so it is safe to sit afterwards.
                candidates.append(("rest_fight", 1000.0 - (closest["dist"] * 0.1)))

        # While HP is being managed by the dry-potion survival branch above,
        # do not spend a mana potion at the same time.
        hp_survival_mode = dry and obs.hp <= self.hp_rest_threshold
        if (not hp_survival_mode and not blue_dry and mp_potion_ready and
                obs.mp <= self.mp_potion_threshold):
            candidates.append(("drink_mp", 1850.0 - obs.mp * 0.5))

        # Normal hunting candidates (including X/C skill choices).
        def side_of(target_item):
            if target_item is None:
                return 1 if facing >= 0 else -1
            if target_item["dx"] < 0:
                return -1
            if target_item["dx"] > 0:
                return 1
            return 1 if facing >= 0 else -1

        in_range = [m for m in reachable if m["dist"] <= self.attack_range]
        nearest_in = in_range[0] if in_range else None
        left_in = [m for m in in_range if m["dx"] < 0]
        right_in = [m for m in in_range if m["dx"] > 0]

        if skills_ready:
            c_side = 0
            if (len(left_in) >= self.group_min_targets or
                    len(right_in) >= self.group_min_targets):
                if len(left_in) > len(right_in):
                    c_side = -1
                elif len(right_in) > len(left_in):
                    c_side = 1
                elif nearest_in is not None:
                    c_side = side_of(nearest_in)
                else:
                    c_side = 1 if facing >= 0 else -1
            if c_side:
                side_list = left_in if c_side < 0 else right_in
                c_min = self.mp_skill_c_min_dry if blue_dry else self.mp_skill_c_min
                if side_list and obs.mp >= c_min:
                    c_target = min(side_list, key=lambda m: m["dist"])
                    add("skill_c",
                        740.0 + min(len(side_list), 6) * 12.0 +
                        (self.attack_range - c_target["dist"]) * 0.2,
                        direction=c_side, target=c_target)
            x_min = self.mp_skill_x_min_dry if blue_dry else self.mp_skill_x_min
            if nearest_in is not None and obs.mp >= x_min:
                add("skill_x", 690.0 + (self.attack_range - nearest_in["dist"]) * 0.3,
                    direction=side_of(nearest_in), target=nearest_in)

        # Keep an already-held skill for a short beat instead of flipping X/C
        # on every tiny change in target counts.  This keeps the skill
        # animation flowing and lets the client auto-repeat at full speed.
        if (not skill_switch_allowed and in_range and
                held_skill in ("skill_x", "skill_c")):
            if held_skill == "skill_x":
                x_min = self.mp_skill_x_min_dry if blue_dry else self.mp_skill_x_min
                if obs.mp >= x_min:
                    add("skill_x", 900.0,
                        direction=side_of(nearest_in), target=nearest_in)
            else:
                c_min = self.mp_skill_c_min_dry if blue_dry else self.mp_skill_c_min
                if obs.mp >= c_min:
                    side = 0
                    if len(left_in) > len(right_in):
                        side = -1
                    elif len(right_in) > len(left_in):
                        side = 1
                    elif nearest_in is not None:
                        side = side_of(nearest_in)
                    else:
                        side = 1 if facing >= 0 else -1
                    side_list = left_in if side < 0 else right_in
                    if side_list:
                        c_target = min(side_list, key=lambda m: m["dist"])
                        add("skill_c", 900.0, direction=side, target=c_target)

        if nearest_in is not None:
            add("attack", 600.0 + (self.attack_range - nearest_in["dist"]) * 0.5,
                direction=side_of(nearest_in), target=nearest_in)
        elif rc is not None:
            duration = max(0.04, min(0.20, (rc["dist"] - self.desired_range) / 650.0))
            add("approach", 400.0 - rc["dist"] * 0.05,
                direction=side_of(rc), target=rc, duration=duration)
        else:
            # No reachable same-floor target: patrol slowly inside the safe
            # bounds. Prefer walking back toward the centre if at a boundary.
            candidates.append(("patrol", 50.0))

        if not candidates:
            return Action("wait", reason="nothing to do", score=0.0)

        # Keep the candidates visible for logging / debugging.
        kind, score = max(candidates, key=lambda kv: kv[1])
        names = sorted(candidates, key=lambda kv: kv[1], reverse=True)
        if kind == "drink_hp":
            return Action("drink_hp", reason="HP below potion threshold", score=score,
                          candidates=names)
        if kind == "drink_mp":
            return Action("drink_mp", reason="MP below blue-potion threshold", score=score,
                          candidates=names)
        if kind == "sit":
            return Action("sit", reason="potions dry; no nearby threat", score=score,
                          candidates=names)
        if kind == "evade":
            direction = -1 if closest and closest["dx"] < 0 else 1
            return Action("evade", direction=direction, reason="critical HP, break contact",
                          score=score, target=closest, candidates=names)
        if kind == "rest_fight":
            if closest is None:
                return Action("wait", reason="no threat", score=0.0, candidates=names)
            if closest["dist"] <= self.attack_range:
                return Action("attack", direction=-1 if closest["dx"] < 0 else 1,
                              reason="clear threat before resting", score=score,
                              target=closest, candidates=names)
            duration = max(0.04, min(0.18, (closest["dist"] - self.desired_range) / 650.0))
            return Action("approach", direction=-1 if closest["dx"] < 0 else 1,
                          reason="approach threat before resting", score=score,
                          target=closest, duration=duration, candidates=names)
        if kind in ("skill_c", "skill_x", "attack", "approach"):
            direction, target_item, duration = meta[kind]
            reasons = {
                "skill_c": "group attack with C",
                "skill_x": "power attack with X",
                "attack": "basic attack nearest same-floor monster",
                "approach": "close distance to monster",
            }
            return Action(kind, direction=direction, reason=reasons[kind], score=score,
                          target=target_item, duration=duration, candidates=names)
        if kind == "patrol":
            direction = -1 if dot[0] >= hi - 1.0 else (1 if dot[0] <= lo + 1.0 else (1 if dot[0] < (lo + hi) / 2 else -1))
            return Action("patrol", direction=direction, reason="no target; patrol", score=score,
                          duration=0.09, candidates=names)
        return Action("wait", reason="fallback", score=0.0, candidates=names)
