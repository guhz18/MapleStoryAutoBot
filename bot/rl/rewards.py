"""Reward functions for the three combat objectives.

In reinforcement learning the optimizer minimizes a loss; equivalently it
maximizes the mode-specific reward assembled here.  HP loss and time are
penalties, while EXP gain and level-ups are progress rewards.  The three modes
only differ in how strongly they trade those terms against each other.
"""
from __future__ import annotations

from dataclasses import dataclass

from bot.rl.actions import is_attack_action, is_pickup_action


@dataclass(frozen=True)
class RewardWeights:
    hp_loss: float
    exp_gain: float
    time: float
    level_up: float
    death: float
    no_kill_grace: float
    no_kill_rate: float
    no_kill_accel: float
    engage_bonus: float
    clean_engage_bonus: float
    clean_kill_bonus: float
    whiff_penalty: float
    move_cost: float
    pickup_bonus: float
    occlusion_pickup_bonus: float
    # Dodge-master shaping: while current HP is below the threshold, an
    # ongoing penalty scales with the deficit and elapsed time.  Other modes
    # leave both values at zero.
    low_hp_threshold: float = 0.0
    low_hp_penalty: float = 0.0


MODE_DODGE = "dodge"
MODE_BERSERK = "berserk"
MODE_BALANCED = "balanced"
MODE_NAMES = (MODE_DODGE, MODE_BERSERK, MODE_BALANCED)
MODE_LABELS = {
    MODE_DODGE: "闪避",
    MODE_BERSERK: "狂暴",
    MODE_BALANCED: "综合",
}

REWARD_TERM_ORDER = (
    "hp_loss", "low_hp_penalty", "exp_gain", "time", "level_up", "death",
    "no_kill_grace", "no_kill_rate", "no_kill_accel",
    "engage_bonus", "clean_engage_bonus", "clean_kill_bonus",
    "whiff_penalty", "move_cost", "pickup_bonus", "occlusion_pickup_bonus",
)
REWARD_TERM_LABELS = {
    "low_hp_penalty": "Low HP penalty",
    "hp_loss": "HP 损失",
    "exp_gain": "EXP 进度",
    "time": "时间",
    "level_up": "升级",
    "death": "死亡",
    "no_kill_grace": "无进度宽限",
    "no_kill_rate": "无进度线性惩罚",
    "no_kill_accel": "无进度二次加速",
    "engage_bonus": "交战",
    "clean_engage_bonus": "无伤交战",
    "clean_kill_bonus": "无伤进度",
    "whiff_penalty": "空击",
    "move_cost": "移动代价",
    "pickup_bonus": "拾取",
    "occlusion_pickup_bonus": "遮挡拾取",
}
REWARD_TERM_NOTES = {
    "low_hp_penalty": "Ongoing penalty while current HP is below the dodge threshold; scales with the deficit and elapsed time",
    "hp_loss": "每损失 1 HP 点的负奖励（HUD 百分比）",
    "exp_gain": "每获得 1 EXP 百分点的奖励（升级时按跨级拆分）",
    "time": "每经过 1 秒的负奖励",
    "level_up": "升级时的单次奖励",
    "death": "HP 归零时的单次惩罚",
    "no_kill_grace": "无 EXP 进度多少秒后开始叠加无进度惩罚",
    "no_kill_rate": "宽限期后每秒的线性惩罚率",
    "no_kill_accel": "宽限期后每秒的二次惩罚系数",
    "engage_bonus": "攻击动作且射程内有目标时，每步奖励",
    "clean_engage_bonus": "上述交战决策本步未掉血时的额外奖励",
    "clean_kill_bonus": "从上次进度以来未掉血且再次取得进度时的奖励",
    "whiff_penalty": "攻击动作但射程内没有目标时的惩罚",
    "move_cost": "按小地图玩家点位移距离计算的移动代价",
    "pickup_bonus": "每次检测到成功拾取的奖励",
    "occlusion_pickup_bonus": "玩家被遮挡时发出拾取动作的每步奖励",
}
REWARD_FORMULA = (
    "r = exp_gain w_exp - hp_loss w_hp - low_hp_penalty - dt w_time "
    "+ level_up w_level - death w_death "
    "- no_kill_penalty + clean_kill_bonus + engage_bonus - whiff_penalty "
    "- route_cost + pickup_bonus + occlusion_pickup_bonus"
)

# A transient HUD redraw / window-focus loss can briefly report a much lower
# EXP reading (for example 33% -> 1.6%) and then recover on the next frame.
# Without a sanity limit that recovery looks like a single huge progress event
# and injects a false outlier reward.  Real level-ups are handled separately
# from the EXP reset heuristic below.
MAX_PLAUSIBLE_EXP_GAIN = 15.0

# Reward units are:
#   * hp_loss:  penalty per HP percentage point lost
#   * exp_gain: reward per EXP percentage point gained
#   * time:     penalty per second of real time
#   * level_up: one-off bonus when the EXP bar resets on a level-up
#   * death:    one-off penalty at zero HP
#
# Typical observations on the tested map are roughly 0.4-0.8 EXP percentage
# points per kill and about 1-4 HP percentage points per hit.  The weights are
# intentionally easy to tune after a longer recording.
MODE_WEIGHTS = {
    MODE_DODGE: RewardWeights(
        hp_loss=4.5, exp_gain=2.0, time=0.04, level_up=25.0, death=250.0,
        no_kill_grace=7.0, no_kill_rate=0.00175, no_kill_accel=0.00006,
        engage_bonus=0.002, clean_engage_bonus=0.015, clean_kill_bonus=6.0,
        whiff_penalty=0.50,
        move_cost=0.006, pickup_bonus=0.25, occlusion_pickup_bonus=0.15,
        low_hp_threshold=55.0, low_hp_penalty=2.0),
    MODE_BERSERK: RewardWeights(
        hp_loss=0.10, exp_gain=3.5, time=0.12, level_up=40.0, death=60.0,
        no_kill_grace=6.0, no_kill_rate=0.002, no_kill_accel=0.00006,
        engage_bonus=0.002, clean_engage_bonus=0.0, clean_kill_bonus=1.0,
        whiff_penalty=0.20,
        move_cost=0.010, pickup_bonus=0.20, occlusion_pickup_bonus=0.10),
    MODE_BALANCED: RewardWeights(
        hp_loss=0.8, exp_gain=2.5, time=0.05, level_up=30.0, death=100.0,
        no_kill_grace=7.0, no_kill_rate=0.0015, no_kill_accel=0.00005,
        engage_bonus=0.002, clean_engage_bonus=0.005, clean_kill_bonus=2.5,
        whiff_penalty=0.35,
        move_cost=0.008, pickup_bonus=0.25, occlusion_pickup_bonus=0.15),
}


def validate_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in MODE_WEIGHTS:
        raise ValueError(f"unknown RL mode: {mode!r}")
    return normalized


def _is_level_up(prev_exp: float, exp: float) -> bool:
    # Same conservative heuristic as the live controller: a large EXP drop
    # that could only be a level-up (not a bar redraw glitch).
    return prev_exp > 60.0 and exp < 35.0


def _base_terms(prev: object, curr: object, weights: RewardWeights,
                dt: float) -> tuple[float, float, bool, float, float]:
    dt = max(0.0, float(dt))
    prev_hp = float(getattr(prev, "hp"))
    curr_hp = float(getattr(curr, "hp"))
    prev_exp = float(getattr(prev, "exp"))
    curr_exp = float(getattr(curr, "exp"))
    hp_loss = max(0.0, prev_hp - curr_hp)
    level_up = _is_level_up(prev_exp, curr_exp)
    if level_up:
        exp_gain = max(0.0, curr_exp) + max(0.0, 100.0 - prev_exp)
    else:
        exp_gain = max(0.0, curr_exp - prev_exp)
        if exp_gain > MAX_PLAUSIBLE_EXP_GAIN:
            # Treat an implausible non-level-up jump as a HUD glitch, not
            # progress.  The next normal observation continues from its own
            # real EXP value; we do not count the artificial recovery.
            exp_gain = 0.0
    low_hp_penalty = 0.0
    if weights.low_hp_threshold > 0.0 and curr_hp < weights.low_hp_threshold:
        deficit = (weights.low_hp_threshold - curr_hp) / weights.low_hp_threshold
        low_hp_penalty = weights.low_hp_penalty * max(0.0, deficit) * dt
    reward = (
        -weights.hp_loss * hp_loss
        - low_hp_penalty
        + weights.exp_gain * exp_gain
        - weights.time * dt
    )
    if level_up:
        reward += weights.level_up
    if curr_hp <= 0.0:
        reward -= weights.death
    return float(reward), exp_gain, level_up, hp_loss, float(low_hp_penalty)


def compute_reward(prev: object, curr: object, mode: str, dt: float) -> float:
    """Compute the base one-step reward from two consecutive HUD snapshots.

    The stateful temporal terms (no-kill timeout, clean-kill bonus and
    in-range engagement shaping) are added by :class:`RewardTracker`.
    """
    weights = MODE_WEIGHTS[validate_mode(mode)]
    return _base_terms(prev, curr, weights, dt)[0]


ATTACK_ACTION_PREFIXES = (
    "normal_attack_", "strong_attack_", "group_attack_",
)


class RewardTracker:
    """Stateful shaped reward for aggressive dodge-and-fight training.

    In addition to the HP/EXP/time objective it tracks:
      * a growing penalty when no kill/progress (EXP gain) occurs for too long;
      * a clean-kill bonus when a kill happens without taking HP damage;
      * small per-decision rewards for attacking monsters that are in range,
        with an extra "clean" component when that step also took no damage.
    """

    def __init__(self, mode: str):
        self.mode = validate_mode(mode)
        self.weights = MODE_WEIGHTS[self.mode]
        self.reset()

    def reset(self) -> None:
        self.since_progress = 0.0
        self._last_progress_at: float | None = None
        self.hp_lost_since_progress = False
        self.stats = {
            "steps": 0,
            "kills": 0,
            "clean_kills": 0,
            "no_kill_steps": 0,
            "engage_steps": 0,
            "clean_engage_steps": 0,
            "hp_lost": 0.0,
            "low_hp_penalty_total": 0.0,
            "exp_gain_total": 0.0,
            "no_kill_penalty_total": 0.0,
            "whiff_steps": 0,
            "whiff_penalty_total": 0.0,
            "moved": 0.0,
            "route_cost_total": 0.0,
            "pickups": 0,
            "pickup_attempts": 0,
            "occlusion_pickup_attempts": 0,
        }
        self.last_breakdown: dict[str, float] = {}

    def step(self, prev: object, curr: object, dt: float, *,
             action_name: str = "", targets_in_range: int = 0,
             moved_distance: float = 0.0,
             now: float | None = None, pickups: int = 0,
             occluded: bool = False) -> float:
        w = self.weights
        dt = max(0.0, float(dt))
        base, exp_gain, level_up, hp_loss, low_hp_penalty = _base_terms(
            prev, curr, w, dt)
        progress = bool(level_up or exp_gain > 1e-6)
        if now is None:
            self.since_progress += dt
        else:
            current = float(now)
            if self._last_progress_at is None:
                self._last_progress_at = current - dt
            # Use wall time here so a policy cannot hide long no-kill stretches
            # behind frequent safety/pickup interruptions.
            self.since_progress = max(0.0, current - self._last_progress_at)

        no_kill_penalty = 0.0
        if not progress:
            overdue = max(0.0, self.since_progress - w.no_kill_grace)
            if overdue > 0.0:
                per_second = w.no_kill_rate * overdue + w.no_kill_accel * overdue * overdue
                no_kill_penalty = per_second * dt
                self.stats["no_kill_steps"] += 1

        clean_kill_bonus = 0.0
        is_clean_progress = (
            progress and not self.hp_lost_since_progress and hp_loss <= 0.0
        )
        if is_clean_progress:
            clean_kill_bonus = w.clean_kill_bonus
            self.stats["clean_kills"] += 1
        if progress:
            self.stats["kills"] += 1
            if now is not None:
                self._last_progress_at = float(now)
            self.since_progress = 0.0
            self.hp_lost_since_progress = False
        elif hp_loss > 0.0:
            self.hp_lost_since_progress = True
        self.stats["hp_lost"] += hp_loss
        self.stats["low_hp_penalty_total"] += low_hp_penalty
        self.stats["exp_gain_total"] += exp_gain

        engage_bonus = 0.0
        attacking = bool(action_name) and is_attack_action(str(action_name))
        if attacking and targets_in_range > 0:
            engage_bonus = w.engage_bonus
            self.stats["engage_steps"] += 1
            if hp_loss <= 0.0:
                engage_bonus += w.clean_engage_bonus
                self.stats["clean_engage_steps"] += 1
        whiff_penalty = 0.0
        if attacking and targets_in_range <= 0:
            whiff_penalty = float(w.whiff_penalty)
            self.stats["whiff_steps"] += 1

        moved = max(0.0, float(moved_distance))
        route_cost = w.move_cost * moved
        pickup_count = max(0, int(pickups))
        pickup_bonus = w.pickup_bonus * pickup_count
        occlusion_pickup_bonus = 0.0
        if occluded and action_name and is_pickup_action(str(action_name)):
            occlusion_pickup_bonus = w.occlusion_pickup_bonus
            self.stats["occlusion_pickup_attempts"] += 1

        reward = (
            base - no_kill_penalty + clean_kill_bonus + engage_bonus
            - whiff_penalty
            - route_cost + pickup_bonus + occlusion_pickup_bonus
        )
        self.stats["steps"] += 1
        self.stats["no_kill_penalty_total"] += no_kill_penalty
        self.stats["whiff_penalty_total"] += whiff_penalty
        self.stats["moved"] += moved
        self.stats["route_cost_total"] += route_cost
        self.stats["pickups"] += pickup_count
        if action_name and is_pickup_action(str(action_name)):
            self.stats["pickup_attempts"] += 1
        self.last_breakdown = {
            "base": float(base),
            "low_hp_penalty": float(low_hp_penalty),
            "no_kill_penalty": float(no_kill_penalty),
            "clean_kill_bonus": float(clean_kill_bonus),
            "engage_bonus": float(engage_bonus),
            "whiff_penalty": float(whiff_penalty),
            "route_cost": float(route_cost),
            "pickup_bonus": float(pickup_bonus),
            "occlusion_pickup_bonus": float(occlusion_pickup_bonus),
            "hp_loss": float(hp_loss),
            "exp_gain": float(exp_gain),
            "overdue": float(max(0.0, self.since_progress - w.no_kill_grace)),
        }
        return float(reward)
