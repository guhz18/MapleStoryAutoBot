from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bot.rl.actions import ACTION_INDEX, ACTION_NAMES, N_ACTIONS
from bot.rl.bc import BCConfig, train_behavior_cloning
from bot.rl.data import Episode, iter_episode_paths, load_episode
from bot.rl.model import (
    MODEL_FORMAT,
    SmallActorCritic,
    aux_to_tensor,
    image_to_tensor,
    load_checkpoint,
    save_checkpoint,
)
from bot.rl.ppo import PPOConfig, PPOTrainer, RolloutBuffer, buffer_from_episodes


def _random_inputs(batch=2, height=72, width=96):
    rng = np.random.default_rng(3)
    images = rng.integers(0, 256, size=(batch, height, width, 3), dtype=np.uint8)
    aux = np.zeros((batch, 2 + N_ACTIONS), dtype=np.float32)
    aux[:, 0] = 0.8
    aux[:, 1] = 0.5
    return image_to_tensor(images), aux_to_tensor(aux)


def test_small_model_output_shapes_and_size():
    model = SmallActorCritic()
    image, aux = _random_inputs()
    logits, value = model(image, aux)
    assert logits.shape == (2, N_ACTIONS)
    assert value.shape == (2,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()
    assert model.parameter_count() < 200_000

    action, logprob, state_value = model.act(image[:1], aux[:1], deterministic=True)
    assert 0 <= action < N_ACTIONS
    assert np.isfinite(logprob)
    assert np.isfinite(state_value)


def test_checkpoint_roundtrip(tmp_path):
    model = SmallActorCritic(input_height=36, input_width=48, channels=8)
    image = torch.rand(1, 3, 36, 48)
    aux = torch.rand(1, 2 + N_ACTIONS)
    with torch.inference_mode():
        expected = model.policy_logits(image, aux)
    path = save_checkpoint(
        tmp_path / "model.pt", model, mode="balanced",
        rl_config={"input_height": 36, "input_width": 48},
        metadata={"note": "test"},
    )
    loaded, payload = load_checkpoint(path)
    with torch.inference_mode():
        actual = loaded.policy_logits(image, aux)
    assert torch.allclose(expected, actual, atol=1e-6)
    assert payload["mode"] == "balanced"
    assert payload["input_height"] == 36
    assert payload["metadata"]["note"] == "test"


def test_legacy_action_head_warm_starts_combo_actions(tmp_path):
    old_names = tuple(ACTION_NAMES[:14])
    old_n = len(old_names)
    old_model = SmallActorCritic(n_actions=old_n, aux_dim=2 + old_n)
    old_payload = {
        "format": MODEL_FORMAT,
        "state_dict": old_model.state_dict(),
        "n_actions": old_n,
        "aux_dim": 2 + old_n,
        "input_height": old_model.input_height,
        "input_width": old_model.input_width,
        "input_channels": old_model.input_channels,
        "history_frames": old_model.history_frames,
        "channels": old_model.channels,
        "action_names": list(old_names),
        "mode": "balanced",
    }
    path = tmp_path / "legacy.pt"
    torch.save(old_payload, path)

    upgraded, payload = load_checkpoint(path)
    assert upgraded.n_actions == N_ACTIONS
    assert upgraded.aux_dim == 2 + N_ACTIONS
    assert payload["action_names"] == list(ACTION_NAMES)
    assert payload["action_space_migrated_from"] == list(old_names)

    # Old image/aux columns and every old action row are preserved exactly
    # when the new action one-hot columns are zero.
    image = torch.rand(1, 3, old_model.input_height, old_model.input_width)
    aux_old = torch.zeros(1, 2 + old_n)
    aux_old[0, :2] = torch.tensor([0.7, 0.3])
    aux_old[0, 2 + ACTION_INDEX["left"]] = 1.0
    aux_new = torch.zeros(1, 2 + N_ACTIONS)
    aux_new[:, :2 + old_n] = aux_old
    with torch.inference_mode():
        before = old_model.policy_logits(image, aux_old)
        after = upgraded.policy_logits(image, aux_new)
    assert torch.allclose(after[:, :old_n], before, atol=1e-6)


def test_gae_matches_reference_calculation():
    buffer = RolloutBuffer()
    image = np.zeros((72, 96, 3), dtype=np.uint8)
    aux = np.zeros((2 + N_ACTIONS,), dtype=np.float32)
    buffer.add(image, aux, 0, -1.0, 1.0, 1.0, False)
    buffer.add(image, aux, 1, -1.0, 2.0, 1.0, True)
    buffer.compute_gae(last_value=999.0, gamma=0.9, gae_lambda=0.8)
    assert buffer.advantages == pytest.approx([1.08, -1.0])
    assert buffer.returns == pytest.approx([2.08, 1.0])


def test_ppo_update_returns_finite_statistics():
    model = SmallActorCritic(channels=8)
    trainer = PPOTrainer(
        model, PPOConfig(epochs=1, minibatch_size=4, seed=1))
    image, aux = _random_inputs(batch=1)
    with torch.inference_mode():
        logits, value = model(image, aux)
        logprob = torch.log_softmax(logits, dim=-1)[0, 0].item()
    buffer = RolloutBuffer()
    _image, _aux = _random_inputs(batch=1)
    raw_image = (_image[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    raw_aux = _aux[0].numpy()
    for i in range(8):
        buffer.add(raw_image, raw_aux, i % N_ACTIONS, logprob, float(value[0]),
                   0.1 * (i + 1), i == 7)
    buffer.compute_gae(last_value=0.0, gamma=0.99, gae_lambda=0.95)
    stats = trainer.update(buffer)
    assert np.isfinite(stats["policy_loss"])
    assert np.isfinite(stats["value_loss"])
    assert np.isfinite(stats["entropy"])
    assert stats["steps"] == 8.0


def test_buffer_from_episodes_forces_file_boundaries():
    images = np.zeros((2, 72, 96, 3), dtype=np.uint8)
    aux = np.zeros((2, 2 + N_ACTIONS), dtype=np.float32)
    actions = np.array([0, 1], dtype=np.int64)
    episodes = [
        Episode(
            images=images, aux=aux, actions=actions,
            rewards=np.array([0.1, 0.2], dtype=np.float32),
            dones=np.array([False, False], dtype=bool),
            logprobs=np.array([-1.0, -1.1], dtype=np.float32),
            values=np.array([0.1, 0.2], dtype=np.float32),
            metadata={"mode": "dodge"},
        ),
        Episode(
            images=images, aux=aux, actions=actions,
            rewards=np.array([0.3, 0.4], dtype=np.float32),
            dones=np.array([True, False], dtype=bool),
            logprobs=np.array([-1.2, -1.3], dtype=np.float32),
            values=np.array([0.3, 0.4], dtype=np.float32),
            metadata={"mode": "dodge"},
        ),
    ]
    buffer = buffer_from_episodes(episodes)
    assert len(buffer) == 4
    assert buffer.dones == [False, True, True, True]
    assert buffer.metadata["modes"] == ["dodge"]
    assert np.isfinite(buffer.returns).all()
    assert np.isfinite(buffer.advantages).all()


def test_behavior_cloning_runs_on_a_tiny_dataset():
    rng = np.random.default_rng(4)
    count = 24
    images = rng.integers(0, 256, size=(count, 36, 48, 3), dtype=np.uint8)
    aux = np.zeros((count, 2 + N_ACTIONS), dtype=np.float32)
    actions = np.array(
        [ACTION_INDEX["normal_attack_hold"], ACTION_INDEX["left"],
         ACTION_INDEX["strong_attack_hold"]] * (count // 3),
        dtype=np.int64,
    )
    episode = Episode(
        images=images, aux=aux, actions=actions,
        rewards=np.zeros(count, dtype=np.float32),
        dones=np.zeros(count, dtype=bool),
        metadata={"source": "expert"},
    )
    model, report = train_behavior_cloning(
        [episode],
        config=BCConfig(epochs=1, batch_size=8, validation_split=0.0, threads=1),
        log=lambda _message: None,
    )
    assert model.input_height == 36 and model.input_width == 48
    assert report["examples"] == count
    assert report["history"][0]["train_loss"] > 0.0


def test_behavior_cloning_can_seed_single_pickup_labels():
    rng = np.random.default_rng(9)
    count = 12
    episode = Episode(
        images=rng.integers(0, 256, size=(count, 36, 48, 3), dtype=np.uint8),
        aux=np.zeros((count, 2 + N_ACTIONS), dtype=np.float32),
        actions=np.full(count, ACTION_INDEX["pickup_burst"], dtype=np.int64),
        rewards=np.zeros(count, dtype=np.float32),
        dones=np.zeros(count, dtype=bool),
        metadata={"source": "expert"},
    )
    model, report = train_behavior_cloning(
        [episode],
        config=BCConfig(epochs=1, batch_size=8, validation_split=0.0,
                        threads=1, pickup_single_fraction=1.0),
        log=lambda _message: None,
    )
    assert report["action_counts"].get(str(ACTION_INDEX["pickup"])) == count
    assert report["pickup_single_fraction"] == 1.0


def test_rl_session_records_completed_episode(tmp_path):
    import time as _time
    from bot.rl.config import DEFAULT_RL_CONFIG
    from bot.rl.runtime import RlCombatSession

    io = SimpleNamespace(
        key_down=lambda key: None,
        key_up=lambda key: None,
        tap=lambda key, duration=0.0, settle=0.0: None,
    )
    model = SmallActorCritic()
    checkpoint = save_checkpoint(tmp_path / "policy.pt", model, mode="dodge")
    record_dir = tmp_path / "rollout"
    session = RlCombatSession(
        policy_path=checkpoint, config=DEFAULT_RL_CONFIG, io=io,
        mode="dodge", record_dir=record_dir, deterministic=False,
        threads=1, log=lambda _message: None,
    )
    frame = np.zeros((DEFAULT_RL_CONFIG.crop_height,
                      DEFAULT_RL_CONFIG.crop_width, 3), dtype=np.uint8)
    obs1 = SimpleNamespace(
        player=(DEFAULT_RL_CONFIG.crop_width / 2,
                DEFAULT_RL_CONFIG.crop_height / 2 - DEFAULT_RL_CONFIG.player_y_offset),
        hp=100, mp=100, exp=10.0)
    obs2 = SimpleNamespace(player=obs1.player, hp=99, mp=95, exp=10.4)
    obs3 = SimpleNamespace(player=obs1.player, hp=98, mp=90, exp=10.8)
    first = session.choose_action(frame, obs1, targets_in_range=1)
    assert first is not None
    session.begin_step(obs2, _time.time() + 0.1)
    second = session.choose_action(frame, obs2, targets_in_range=1)
    assert second is not None
    session.continue_episode()
    session.begin_step(obs3, _time.time() + 0.2)
    session.end_episode()
    session.close()
    episodes = [load_episode(p) for p in iter_episode_paths(record_dir)]
    assert len(episodes) == 1
    episode = episodes[0]
    assert len(episode) == 2
    assert episode.dones.tolist() == [False, True]
    assert episode.actions.tolist() == [first.action_id, second.action_id]
    assert episode.logprobs is not None and episode.values is not None
    assert episode.metadata["mode"] == "dodge"


def test_rl_face_direction_releases_held_keys_and_taps():
    from bot.rl.actions import KeyController
    from bot.rl.runtime import RlCombatSession

    class FakeIO:
        def __init__(self):
            self.events = []

        def key_down(self, key):
            self.events.append(("down", key))

        def key_up(self, key):
            self.events.append(("up", key))

        def tap(self, key, duration=0.0, settle=0.0):
            self.events.append(("tap", key))

    io = FakeIO()
    controller = KeyController(io, sleep=lambda _seconds: None)
    session = object.__new__(RlCombatSession)
    session.key_controller = controller
    session.io = io
    controller.apply(ACTION_INDEX["left"])
    io.events.clear()
    session.face_direction(1)
    assert io.events == [("up", "left"), ("tap", "right")]
    assert controller.held_keys == set()


def test_rl_session_accepts_occlusion_fallback_and_pickup_reward(tmp_path):
    import time as _time
    from bot.rl.config import DEFAULT_RL_CONFIG
    from bot.rl.runtime import RlCombatSession

    io = SimpleNamespace(
        key_down=lambda key: None,
        key_up=lambda key: None,
        tap=lambda key, duration=0.0, settle=0.0: None,
    )
    model = SmallActorCritic()
    checkpoint = save_checkpoint(tmp_path / "policy.pt", model, mode="balanced")
    session = RlCombatSession(
        policy_path=checkpoint, config=DEFAULT_RL_CONFIG, io=io,
        mode="balanced", record_dir=None, deterministic=False,
        threads=1, log=lambda _message: None,
    )
    frame = np.zeros((DEFAULT_RL_CONFIG.crop_height,
                      DEFAULT_RL_CONFIG.crop_width, 3), dtype=np.uint8)
    hidden = SimpleNamespace(player=None, hp=100, mp=100, exp=10.0,
                             dot=(50.0, 25.0))
    decision = session.choose_action(
        frame, hidden, targets_in_range=0,
        player_xy=(100.0, 200.0), player_visible=False)
    assert decision is not None
    session.begin_step(
        SimpleNamespace(player=None, hp=100, mp=100, exp=10.0,
                        dot=(50.0, 25.0)),
        _time.time() + 0.1, pickups=2)
    assert session.occluded_steps == 1
    assert session.tracker.stats["pickups"] == 2
    session.end_episode()
    session.close()
