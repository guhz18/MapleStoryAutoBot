import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot.policy import ActionModel


class Obs:
    def __init__(self, hp=100, mp=100, dot=(100.0, 173.5), player=(1000.0, 574.0), monsters=()):
        self.hp = hp
        self.mp = mp
        self.dot = dot
        self.player = player
        self.monsters = list(monsters)
        self.exp = 50.0


def decide(model, obs, *, skills_ready=True, blue_dry=False, hp_dry=False, sitting=False,
           hp_ready=True, mp_ready=True, held_skill=None, skill_switch_allowed=True,
           dry_rest=False):
    same = model.same_floor(obs, obs.monsters)
    return model.decide(
        obs, same, (68.0, 128.0), sitting=sitting, facing=1, dry=hp_dry,
        last_hp=obs.hp, sit_since=99.0, sit_start_hp=obs.hp, now=100.0,
        mp=obs.mp, blue_dry=blue_dry, skills_ready=skills_ready,
        hp_potion_ready=hp_ready, mp_potion_ready=mp_ready,
        held_skill=held_skill, skill_switch_allowed=skill_switch_allowed,
        dry_rest=dry_rest,
    )


def test_group_prefers_c():
    m = ActionModel()
    monsters = [dict(kind="octopus", x=1050, top=454), dict(kind="octopus", x=1110, top=454)]
    a = decide(m, Obs(monsters=monsters))
    assert a.kind == "skill_c", a
    assert a.direction == 1


def test_single_prefers_x_when_ready():
    m = ActionModel()
    monsters = [dict(kind="octopus", x=1080, top=454)]
    a = decide(m, Obs(monsters=monsters))
    assert a.kind == "skill_x", a


def test_cooldown_falls_back_to_basic():
    m = ActionModel()
    monsters = [dict(kind="octopus", x=1080, top=454)]
    a = decide(m, Obs(monsters=monsters), skills_ready=False)
    assert a.kind == "attack", a


def test_low_mp_drinks_blue():
    m = ActionModel()
    m.mp_potion_threshold = 30
    a = decide(m, Obs(mp=20))
    assert a.kind == "drink_mp", a


def test_low_hp_has_priority_over_mp_potion():
    m = ActionModel()
    m.mp_potion_threshold = 30
    a = decide(m, Obs(hp=50, mp=20))
    assert a.kind == "drink_hp", a


def test_blue_dry_disables_x_below_reserve_but_keeps_group_c():
    m = ActionModel()
    one = [dict(kind="octopus", x=1080, top=454)]
    a = decide(m, Obs(mp=30, monsters=one), blue_dry=True)
    assert a.kind == "attack", a
    two = [dict(kind="octopus", x=1050, top=454), dict(kind="octopus", x=1110, top=454)]
    a = decide(m, Obs(mp=30, monsters=two), blue_dry=True)
    assert a.kind == "skill_c", a


def test_no_targets_no_skill():
    m = ActionModel()
    a = decide(m, Obs(mp=100))
    assert a.kind == "patrol", a


def test_blue_potion_cooldown_suppresses_another_drink():
    m = ActionModel()
    m.mp_potion_threshold = 30
    a = decide(m, Obs(mp=20), mp_ready=False)
    assert a.kind != "drink_mp", a


def test_default_blue_threshold_only_triggers_at_empty():
    m = ActionModel()
    assert m.hp_potion_threshold == 50
    assert m.mp_potion_threshold == 0
    assert decide(m, Obs(mp=20)).kind != "drink_mp"
    assert decide(m, Obs(mp=0)).kind == "drink_mp"


def test_hp_potion_cooldown_suppresses_another_drink():
    m = ActionModel()
    a = decide(m, Obs(hp=50, mp=80), hp_ready=False)
    assert a.kind != "drink_hp", a


def test_critical_hp_bypasses_potion_cooldown():
    m = ActionModel()
    a = decide(m, Obs(hp=20, mp=80), hp_ready=False)
    assert a.kind == "drink_hp", a


def test_holding_skill_keeps_it_while_switch_is_locked():
    m = ActionModel()
    two = [dict(kind="octopus", x=1050, top=454), dict(kind="octopus", x=1110, top=454)]
    a = decide(m, Obs(monsters=two), held_skill="skill_x", skill_switch_allowed=False)
    assert a.kind == "skill_x", a


def test_dry_rest_mode_ignores_nearby_monsters():
    m = ActionModel()
    monsters = [dict(kind="octopus", x=1080, top=454)]
    a = decide(m, Obs(hp=60, monsters=monsters), hp_dry=True, dry_rest=True)
    assert a.kind == "sit", a
    a = decide(m, Obs(hp=60, monsters=monsters), hp_dry=True,
               sitting=True, dry_rest=True)
    assert a.kind == "wait", a


def test_dry_rest_requires_full_hp_and_mp():
    m = ActionModel()
    wait = decide(m, Obs(hp=90, mp=100), hp_dry=True, sitting=True, dry_rest=True)
    assert wait.kind == "wait", wait
    wait = decide(m, Obs(hp=100, mp=90), hp_dry=True, sitting=True, dry_rest=True)
    assert wait.kind == "wait", wait
    full = decide(m, Obs(hp=100, mp=100), hp_dry=True, sitting=True, dry_rest=True)
    assert full.kind == "stand", full
    still_resting = m.decide(
        Obs(hp=80, mp=40), [], (68.0, 128.0), sitting=True, facing=1, dry=True,
        last_hp=80, sit_since=0.0, sit_start_hp=80, now=1000.0, mp=40,
        dry_rest=True,
    )
    assert still_resting.kind == "wait", still_resting


def test_dry_critical_attack_has_policy_metadata():
    m = ActionModel()
    monsters = [dict(kind="octopus", x=900, top=454)]
    a = decide(m, Obs(hp=20, dot=(68.2, 174.5), monsters=monsters),
               hp_dry=True, skills_ready=False)
    assert a.kind == "attack", a


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
