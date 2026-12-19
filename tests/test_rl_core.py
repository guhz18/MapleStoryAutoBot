from types import SimpleNamespace

import numpy as np
import pytest

from bot.rl.actions import (
    ACTION_INDEX,
    ACTION_NAMES,
    ACTION_SPECS,
    KeyController,
)
from bot.rl.config import RlConfig
from bot.rl.data import (
    Episode,
    RolloutRecorder,
    iter_episode_paths,
    load_episode,
    save_episode,
)
from bot.rl.expert import RlExpertRecorder
from bot.rl.legacy_map import map_legacy_action
from bot.rl.observation import (
    DEFAULT_RL_CONFIG,
    crop_rect,
    encode_aux,
    extract_local_crop,
    make_rl_observation,
)
from bot.rl.rewards import (
    MODE_BALANCED,
    MODE_BERSERK,
    MODE_DODGE,
    RewardTracker,
    compute_reward,
)


class _FakeIO:
    def __init__(self):
        self.events = []

    def key_down(self, key):
        self.events.append(("down", key))

    def key_up(self, key):
        self.events.append(("up", key))

    def tap(self, key, duration=0.0, settle=0.0):
        self.events.append(("tap", key, duration))


def test_action_map_is_stable():
    assert ACTION_NAMES[0] == "noop"
    assert ACTION_INDEX["normal_attack_hold"] == 6
    assert len(set(ACTION_NAMES)) == len(ACTION_SPECS)
    assert set(ACTION_NAMES) == {
        "noop", "left", "right", "up", "down", "jump",
        "normal_attack_hold", "normal_attack_tap",
        "strong_attack_hold", "strong_attack_tap",
        "group_attack_hold", "group_attack_tap",
        "pickup", "pickup_burst",
        "left_jump", "right_jump", "jump_up",
        "left_jump_up", "right_jump_up",
        "left_jump_normal_attack", "right_jump_normal_attack",
        "left_jump_strong_attack", "right_jump_strong_attack",
        "left_jump_group_attack", "right_jump_group_attack",
        "pickup_while_moving", "pickup_burst_while_moving",
    }
    # Potions, drop, sitting and buffs still belong to the safety layer.
    assert "drop" not in ACTION_NAMES
    assert "drink_hp" not in ACTION_NAMES
    assert len(ACTION_NAMES) == 27


def test_legacy_action_mapping():
    ns = SimpleNamespace
    assert map_legacy_action(ns(kind="attack", direction=-1)) == (
        ACTION_INDEX["normal_attack_hold"])
    assert map_legacy_action(ns(kind="attack", direction=1), attack_hold=False) == (
        ACTION_INDEX["normal_attack_tap"])
    assert map_legacy_action(ns(kind="skill_x", direction=1)) == (
        ACTION_INDEX["strong_attack_hold"])
    assert map_legacy_action(ns(kind="skill_c", direction=-1), hold_skills=False) == (
        ACTION_INDEX["group_attack_tap"])
    assert map_legacy_action(ns(kind="approach", direction=-1)) == ACTION_INDEX["left"]
    assert map_legacy_action(ns(kind="evade", direction=1)) == ACTION_INDEX["right"]
    assert map_legacy_action(ns(kind="jump", direction=0)) == ACTION_INDEX["jump"]
    assert map_legacy_action(ns(kind="drop_down", direction=0)) is None
    assert map_legacy_action(ns(kind="pickup", direction=0)) == (
        ACTION_INDEX["pickup_burst"])
    assert map_legacy_action(ns(kind="drink_hp", direction=0)) is None


def test_key_controller_holds_keys_until_changed():
    io = _FakeIO()
    controller = KeyController(io, sleep=lambda _seconds: None)

    controller.apply(ACTION_INDEX["left"])
    assert controller.held_keys == {"left"}
    controller.apply(ACTION_INDEX["left"])
    assert io.events == [("down", "left")]

    controller.apply(ACTION_INDEX["right"])
    assert controller.held_keys == {"right"}
    assert io.events[-2:] == [("up", "left"), ("down", "right")]

    controller.apply(ACTION_INDEX["normal_attack_hold"])
    assert controller.held_keys == {"normal_attack"}
    assert io.events[-2:] == [("up", "right"), ("down", "normal_attack")]

    controller.apply(ACTION_INDEX["noop"])
    assert controller.held_keys == set()
    assert io.events[-1] == ("up", "normal_attack")

    controller.release_all()
    assert io.events[-1] == ("up", "normal_attack")


def test_key_controller_taps_attacks_and_jump():
    io = _FakeIO()
    controller = KeyController(io, sleep=lambda _seconds: None)

    controller.apply(ACTION_INDEX["jump"])
    controller.apply(ACTION_INDEX["normal_attack_tap"])
    controller.apply(ACTION_INDEX["strong_attack_tap"])
    controller.apply(ACTION_INDEX["group_attack_tap"])
    assert io.events == [
        ("tap", "jump", 0.06),
        ("tap", "normal_attack", 0.06),
        ("tap", "strong_attack", 0.06),
        ("tap", "group_attack", 0.06),
    ]


def test_key_controller_executes_jump_rope_and_jump_attack_combos():
    io = _FakeIO()
    sleeps = []
    controller = KeyController(io, sleep=sleeps.append)

    controller.apply(ACTION_INDEX["left_jump"])
    assert controller.held_keys == {"left"}
    assert io.events[-2:] == [("down", "left"), ("tap", "jump", 0.06)]

    controller.apply(ACTION_INDEX["left_jump_up"])
    assert controller.held_keys == {"left", "up"}
    assert io.events[-2:] == [("tap", "jump", 0.06), ("down", "up")]
    assert sleeps == [0.06, 0.26]

    controller.apply(ACTION_INDEX["noop"])
    assert controller.held_keys == set()

    io2 = _FakeIO()
    attack = KeyController(io2, sleep=lambda _seconds: None)
    attack.apply(ACTION_INDEX["left_jump_normal_attack"])
    assert attack.held_keys == {"left", "normal_attack"}
    assert io2.events == [
        ("down", "left"), ("tap", "jump", 0.06), ("down", "normal_attack"),
    ]


def test_pickup_while_moving_preserves_the_held_movement_key():
    io = _FakeIO()
    controller = KeyController(io, sleep=lambda _seconds: None)
    controller.apply(ACTION_INDEX["left"])
    io.events.clear()
    controller.apply(ACTION_INDEX["pickup_while_moving"])
    assert controller.held_keys == {"left"}
    assert io.events == [("tap", "pickup", 0.06)]
    controller.apply(ACTION_INDEX["noop"])
    assert controller.held_keys == set()
    assert controller.held_keys == set()


def test_key_controller_emits_single_and_burst_pickup():
    io = _FakeIO()
    sleeps = []
    controller = KeyController(io, sleep=sleeps.append)
    controller.apply(ACTION_INDEX["pickup"])
    controller.apply(ACTION_INDEX["pickup_burst"])
    assert io.events == [
        ("tap", "pickup", 0.06),
    ] + [("tap", "pickup", 0.06)] * 6
    assert sleeps == [0.075] * 5
    assert controller.held_keys == set()


def test_local_crop_is_centered_and_downsampled():
    frame = np.zeros((400, 500, 3), dtype=np.uint8)
    frame[195:205, 245:255] = (255, 0, 0)
    config = RlConfig(crop_width=100, crop_height=80,
                      input_width=10, input_height=8, player_y_offset=0)
    left, top, width, height = crop_rect((250.0, 200.0), frame.shape, config)
    assert (left, top, width, height) == (200, 160, 100, 80)
    crop = extract_local_crop(frame, (250.0, 200.0), config)
    assert crop.shape == (8, 10, 3)
    assert crop.dtype == np.uint8
    # The bright center block must survive the resize.
    assert crop.max(axis=(0, 1))[0] > 0

    empty = extract_local_crop(frame, (0.0, 0.0), config)
    assert empty.shape == (8, 10, 3)
    assert empty.max() == 0


def test_default_crop_and_aux_dimensions():
    image = np.zeros((DEFAULT_RL_CONFIG.crop_height,
                      DEFAULT_RL_CONFIG.crop_width, 3), dtype=np.uint8)
    crop = extract_local_crop(
        image,
        (DEFAULT_RL_CONFIG.crop_width / 2,
         DEFAULT_RL_CONFIG.crop_height / 2 - DEFAULT_RL_CONFIG.player_y_offset),
        DEFAULT_RL_CONFIG,
    )
    assert crop.shape == (DEFAULT_RL_CONFIG.input_height,
                          DEFAULT_RL_CONFIG.input_width, 3)
    aux = encode_aux(75, 40, ACTION_INDEX["normal_attack_hold"], len(ACTION_NAMES))
    assert aux.shape == (2 + len(ACTION_NAMES),)
    assert aux[0] == pytest.approx(0.75)
    assert aux[1] == pytest.approx(0.4)
    assert aux[2 + ACTION_INDEX["normal_attack_hold"]] == 1.0
    assert aux.sum() == pytest.approx(2.15)

    obs = make_rl_observation(
        image, hp=70, mp=20, exp=12.5,
        player=(DEFAULT_RL_CONFIG.crop_width / 2,
                DEFAULT_RL_CONFIG.crop_height / 2 - DEFAULT_RL_CONFIG.player_y_offset),
        prev_action=0, n_actions=len(ACTION_NAMES),
    )
    assert obs.image.shape == (DEFAULT_RL_CONFIG.input_height,
                               DEFAULT_RL_CONFIG.input_width, 3)
    assert obs.hp == 70 and obs.mp == 20 and obs.exp == 12.5


def test_reward_modes_trade_damage_against_exp():
    prev = SimpleNamespace(hp=100, mp=100, exp=10.0)
    risky = SimpleNamespace(hp=99, mp=100, exp=10.8)
    safe = SimpleNamespace(hp=100, mp=100, exp=10.8)
    dodge_risky = compute_reward(prev, risky, MODE_DODGE, dt=4.0)
    berserk_risky = compute_reward(prev, risky, MODE_BERSERK, dt=4.0)
    balanced_risky = compute_reward(prev, risky, MODE_BALANCED, dt=4.0)
    assert dodge_risky < 0
    assert berserk_risky > 0
    assert dodge_risky < balanced_risky < berserk_risky

    assert compute_reward(prev, safe, MODE_DODGE, dt=4.0) > 0
    assert (compute_reward(prev, safe, MODE_BERSERK, dt=4.0)
            > compute_reward(prev, safe, MODE_BALANCED, dt=4.0)
            > compute_reward(prev, safe, MODE_DODGE, dt=4.0))
    with pytest.raises(ValueError):
        compute_reward(prev, safe, "unknown", dt=4.0)


def test_reward_level_up_and_death_penalties():
    prev = SimpleNamespace(hp=100, mp=100, exp=90.0)
    level = SimpleNamespace(hp=100, mp=100, exp=5.0)
    reward = compute_reward(prev, level, MODE_BALANCED, dt=1.0)
    assert reward > 0

    before_death = SimpleNamespace(hp=20, mp=100, exp=5.0)
    dead = SimpleNamespace(hp=0, mp=100, exp=5.0)
    alive = SimpleNamespace(hp=20, mp=100, exp=5.0)
    assert (compute_reward(before_death, dead, MODE_BERSERK, dt=1.0)
            < compute_reward(before_death, alive, MODE_BERSERK, dt=1.0))


def test_reward_tracker_penalizes_pure_evasion_progressively():
    tracker = RewardTracker(MODE_DODGE)
    idle = SimpleNamespace(hp=100, mp=100, exp=10.0)
    for _ in range(7):
        tracker.step(idle, idle, 1.0)
    assert tracker.last_breakdown["no_kill_penalty"] == 0.0
    reward_one = tracker.step(idle, idle, 1.0)
    penalty_one = tracker.last_breakdown["no_kill_penalty"]
    reward_ten = tracker.step(idle, idle, 1.0)
    penalty_two = tracker.last_breakdown["no_kill_penalty"]
    assert penalty_one > 0.0
    assert penalty_two > penalty_one
    assert reward_ten < reward_one < 0.0
    assert tracker.stats["no_kill_steps"] >= 2

    # A kill/progress resets the no-kill timer.
    progressed = SimpleNamespace(hp=100, mp=100, exp=10.4)
    tracker.step(idle, progressed, 0.1)
    tracker.step(progressed, progressed, 1.0)
    assert tracker.last_breakdown["no_kill_penalty"] == 0.0


def test_reward_tracker_pays_clean_kill_bonus_only_without_damage():
    tracker = RewardTracker(MODE_DODGE)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    killed = SimpleNamespace(hp=100, mp=100, exp=10.4)
    reward = tracker.step(before, killed, 1.0)
    assert tracker.last_breakdown["clean_kill_bonus"] == pytest.approx(6.0)
    assert tracker.stats["clean_kills"] == 1
    assert reward > 0.0

    damaged_tracker = RewardTracker(MODE_DODGE)
    damaged = SimpleNamespace(hp=96, mp=100, exp=10.0)
    damaged_tracker.step(before, damaged, 1.0)
    damaged_tracker.step(damaged, SimpleNamespace(hp=96, mp=100, exp=10.4), 1.0)
    assert damaged_tracker.last_breakdown["clean_kill_bonus"] == 0.0
    assert damaged_tracker.stats["clean_kills"] == 0


def test_reward_tracker_ignores_implausible_exp_recovery():
    tracker = RewardTracker(MODE_BALANCED)
    before = SimpleNamespace(hp=100, mp=100, exp=33.33)
    low = SimpleNamespace(hp=100, mp=100, exp=1.61)
    recovered = SimpleNamespace(hp=100, mp=100, exp=33.33)
    tracker.step(before, low, 0.5)
    tracker.step(low, recovered, 0.5)
    assert tracker.last_breakdown["exp_gain"] == 0.0
    assert tracker.stats["kills"] == 0
    assert tracker.stats["exp_gain_total"] == 0.0


def test_reward_tracker_incentivizes_clean_attacks_in_range():
    tracker = RewardTracker(MODE_DODGE)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    kept = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(before, kept, 0.1, action_name="normal_attack_hold",
                 targets_in_range=1)
    assert tracker.last_breakdown["engage_bonus"] == pytest.approx(0.017)
    assert tracker.stats["engage_steps"] == 1
    assert tracker.stats["clean_engage_steps"] == 1

    far = RewardTracker(MODE_DODGE)
    far.step(before, kept, 0.1, action_name="normal_attack_hold",
             targets_in_range=0)
    assert far.last_breakdown["engage_bonus"] == 0.0
    assert far.last_breakdown["whiff_penalty"] == pytest.approx(0.5)
    assert far.stats["whiff_steps"] == 1
    assert far.stats["whiff_penalty_total"] == pytest.approx(0.5)

    # A movement action with no target is not a whiff, even with zero targets.
    moving = RewardTracker(MODE_DODGE)
    moving.step(before, kept, 0.1, action_name="left", targets_in_range=0)
    assert moving.last_breakdown["whiff_penalty"] == 0.0
    assert moving.stats["whiff_steps"] == 0


def test_dodge_low_hp_threshold_penalizes_the_deficit():
    tracker = RewardTracker(MODE_DODGE)
    low = SimpleNamespace(hp=40, mp=100, exp=10.0)
    tracker.step(low, low, 1.0)
    expected = 2.0 * (55.0 - 40.0) / 55.0
    assert tracker.last_breakdown["low_hp_penalty"] == pytest.approx(expected)
    assert tracker.stats["low_hp_penalty_total"] == pytest.approx(expected)
    assert tracker.stats["hp_lost"] == 0.0

    at_threshold = RewardTracker(MODE_DODGE)
    safe = SimpleNamespace(hp=55, mp=100, exp=10.0)
    at_threshold.step(safe, safe, 1.0)
    assert at_threshold.last_breakdown["low_hp_penalty"] == 0.0

    balanced = RewardTracker(MODE_BALANCED)
    balanced.step(low, low, 1.0)
    assert balanced.last_breakdown["low_hp_penalty"] == 0.0


def test_jump_attack_combos_count_as_attacks_and_pickup_preserves_movement():
    tracker = RewardTracker(MODE_DODGE)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    kept = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(before, kept, 0.1,
                 action_name="left_jump_strong_attack", targets_in_range=1)
    assert tracker.stats["engage_steps"] == 1
    assert tracker.last_breakdown["engage_bonus"] == pytest.approx(0.017)

    pickup = RewardTracker(MODE_DODGE)
    pickup.step(before, kept, 0.1,
                action_name="pickup_while_moving", occluded=True)
    assert pickup.stats["pickup_attempts"] == 1
    assert pickup.last_breakdown["occlusion_pickup_bonus"] == pytest.approx(0.15)


def test_reward_tracker_pays_pickup_bonus_and_records_attempts():
    tracker = RewardTracker(MODE_BALANCED)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(before, before, 0.1, action_name="pickup_burst",
                 pickups=2)
    assert tracker.last_breakdown["pickup_bonus"] == pytest.approx(0.5)
    assert tracker.stats["pickups"] == 2
    assert tracker.stats["pickup_attempts"] == 1


def test_reward_tracker_rewards_pickup_attempt_while_occluded():
    tracker = RewardTracker(MODE_BALANCED)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(before, before, 0.1, action_name="pickup_burst",
                 pickups=0, occluded=True)
    assert tracker.last_breakdown["occlusion_pickup_bonus"] == pytest.approx(0.15)
    assert tracker.stats["occlusion_pickup_attempts"] == 1


def test_reward_tracker_charges_route_cost():
    tracker = RewardTracker(MODE_DODGE)
    before = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(before, before, 0.1, action_name="right", moved_distance=5.0)
    assert tracker.last_breakdown["route_cost"] == pytest.approx(0.03)
    assert tracker.stats["moved"] == pytest.approx(5.0)


def test_reward_tracker_counts_wall_time_across_safety_gaps():
    tracker = RewardTracker(MODE_DODGE)
    idle = SimpleNamespace(hp=100, mp=100, exp=10.0)
    tracker.step(idle, idle, 0.1, now=100.0)
    assert tracker.last_breakdown["no_kill_penalty"] == 0.0
    tracker.step(idle, idle, 0.1, now=115.0)
    penalty = tracker.last_breakdown["no_kill_penalty"]
    assert penalty > 0.001
    tracker.step(idle, idle, 0.1, now=115.1)
    assert tracker.last_breakdown["no_kill_penalty"] > penalty


def test_dataset_roundtrip(tmp_path):
    images = np.random.default_rng(7).integers(
        0, 256, size=(3, 72, 96, 3), dtype=np.uint8)
    aux = np.zeros((3, 2 + len(ACTION_NAMES)), dtype=np.float32)
    episode = Episode(
        images=images,
        aux=aux,
        actions=np.array([0, 1, 2], dtype=np.int64),
        rewards=np.array([0.0, 1.0, -0.5], dtype=np.float32),
        dones=np.array([False, False, True], dtype=bool),
        logprobs=np.array([-1.0, -0.5, -2.0], dtype=np.float32),
        values=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        metadata={"mode": MODE_BALANCED, "note": "测试"},
    )
    path = save_episode(tmp_path / "episode_000001", episode)
    loaded = load_episode(path)
    assert loaded.metadata == episode.metadata
    assert loaded.images.shape == images.shape
    assert loaded.actions.tolist() == [0, 1, 2]
    assert np.array_equal(loaded.images, images)
    assert loaded.logprobs is not None and loaded.values is not None
    assert list(iter_episode_paths(tmp_path)) == [path]


def test_legacy_rollout_one_hot_vector_is_padded_for_new_combos(tmp_path):
    old_names = list(ACTION_NAMES[:14])
    images = np.zeros((2, 72, 96, 3), dtype=np.uint8)
    aux = np.zeros((2, 2 + len(old_names)), dtype=np.float32)
    aux[:, 0] = 0.75
    aux[:, 1] = 0.25
    aux[0, 2 + ACTION_INDEX["left"]] = 1.0
    episode = Episode(
        images=images,
        aux=aux,
        actions=np.array([ACTION_INDEX["left"], ACTION_INDEX["jump"]],
                         dtype=np.int64),
        rewards=np.zeros(2, dtype=np.float32),
        dones=np.array([False, True], dtype=bool),
        metadata={"action_names": old_names, "source": "rl"},
    )
    path = save_episode(tmp_path / "episode_000001", episode)
    loaded = load_episode(path)
    assert loaded.aux.shape == (2, 2 + len(ACTION_NAMES))
    assert np.array_equal(loaded.aux[:, :2 + len(old_names)], aux)
    assert np.all(loaded.aux[:, 2 + len(old_names):] == 0.0)
    assert loaded.actions.tolist() == episode.actions.tolist()
    assert loaded.metadata["original_action_names"] == old_names


def test_rollout_recorder_flushes_numbered_chunks(tmp_path):
    recorder = RolloutRecorder(tmp_path, max_steps=2,
                               metadata={"mode": MODE_DODGE})
    image = np.zeros((72, 96, 3), dtype=np.uint8)
    aux = np.zeros((2 + len(ACTION_NAMES),), dtype=np.float32)
    recorder.add(image, aux, 0, 0.0, False, logprob=-1.0, value=0.0)
    recorder.add(image, aux, 1, 1.0, False, logprob=-0.5, value=0.1)
    first = tmp_path / "episode_000001.npz"
    assert first.exists()
    assert recorder.pending == 0
    loaded_first = load_episode(first)
    assert loaded_first.actions.tolist() == [0, 1]
    assert loaded_first.dones.tolist() == [False, True]
    assert loaded_first.metadata["mode"] == MODE_DODGE

    recorder.add(image, aux, 2, 0.5, False)
    recorder.flush(done=False)
    second = tmp_path / "episode_000002.npz"
    assert second.exists()
    loaded_second = load_episode(second)
    assert loaded_second.actions.tolist() == [2]
    assert loaded_second.dones.tolist() == [False]


def test_rollout_recorder_creates_missing_output_directory(tmp_path):
    target = tmp_path / "new" / "expert"
    recorder = RolloutRecorder(target, max_steps=2)
    assert target.is_dir()
    assert recorder.pending == 0


def test_expert_recorder_writes_local_crops_and_labels(tmp_path):
    config = RlConfig(crop_width=100, crop_height=80,
                      input_width=10, input_height=8, player_y_offset=0)
    recorder = RlExpertRecorder(tmp_path, config=config, log=lambda _m: None)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[90:110, 90:110] = 255
    obs = SimpleNamespace(player=(100.0, 100.0), hp=80, mp=45, exp=3.5)
    assert recorder.record(
        frame, obs, SimpleNamespace(kind="attack", direction=-1)) is True
    assert recorder.record(
        frame, obs, SimpleNamespace(kind="approach", direction=1)) is True
    assert recorder.record(
        frame, obs, SimpleNamespace(kind="drink_hp", direction=0)) is False
    recorder.close()

    paths = list(iter_episode_paths(tmp_path))
    assert len(paths) == 1
    episode = load_episode(paths[0])
    assert episode.images.shape == (2, 8, 10, 3)
    assert episode.actions.tolist() == [
        ACTION_INDEX["normal_attack_hold"], ACTION_INDEX["right"]]
    assert episode.metadata["source"] == "expert"
    assert episode.aux.shape == (2, 2 + len(ACTION_NAMES))


def test_expert_migration_keeps_pickup_but_drops_drop():
    from scripts.rl_migrate_expert import migrate as migrate_expert

    old_names = (
        "noop", "left", "right", "up", "down", "jump", "drop",
        "attack_hold", "attack_tap", "skill_x_hold", "skill_x_tap",
        "skill_c_hold", "skill_c_tap", "pickup",
    )
    images = np.zeros((2, 72, 96, 3), dtype=np.uint8)
    aux = np.zeros((2, 2 + len(old_names)), dtype=np.float32)
    aux[:, 0] = 0.8
    aux[:, 1] = 0.4
    episode = Episode(
        images=images, aux=aux,
        actions=np.array([6, 13], dtype=np.int64),
        rewards=np.zeros(2, dtype=np.float32),
        dones=np.array([False, True], dtype=bool),
        metadata={"action_names": list(old_names), "source": "expert"},
    )
    converted, kept, skipped = migrate_expert(episode)
    assert converted is not None
    assert kept == 1 and skipped == 1
    assert converted.actions.tolist() == [ACTION_INDEX["pickup_burst"]]
    assert converted.aux.shape == (1, 2 + len(ACTION_NAMES))
    assert converted.aux[0, 2 + ACTION_INDEX["noop"]] == 1.0
    assert converted.metadata["original_action_names"] == list(old_names)
