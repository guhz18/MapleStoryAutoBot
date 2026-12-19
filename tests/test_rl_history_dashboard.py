import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bot.rl.actions import ACTION_INDEX, N_ACTIONS
from bot.rl.bc import BCConfig, train_behavior_cloning
from bot.rl.data import Episode, load_episode
from bot.rl.history import (
    history_tier,
    split_history_input,
    stack_episode_history,
    stack_history_frames,
)
from bot.rl.model import (
    SmallActorCritic,
    inflate_history_model,
    load_checkpoint,
    save_checkpoint,
)
from bot.rl.ppo import PPOConfig, PPOTrainer, RolloutBuffer


def _input_tensor(batch=2, channels=3, height=36, width=48):
    return torch.rand(batch, channels, height, width)


def test_history_stack_pads_oldest_and_resets_after_done():
    images = np.zeros((5, 2, 2, 3), dtype=np.uint8)
    for i in range(5):
        images[i, :, :, :] = i
    dones = np.array([False, True, False, False, True], dtype=bool)
    stacked = stack_episode_history(images, dones, 3)
    frames = [split_history_input(stacked[i], 3) for i in range(5)]
    # t=0,1: same episode, padded with the first available frame.
    assert [int(frame[0, 0, 0]) for frame in frames[0]] == [0, 0, 0]
    assert [int(frame[0, 0, 0]) for frame in frames[1]] == [0, 0, 1]
    # t=1 is terminal, so t=2 starts with no previous episode history.
    assert [int(frame[0, 0, 0]) for frame in frames[2]] == [2, 2, 2]
    assert [int(frame[0, 0, 0]) for frame in frames[3]] == [2, 2, 3]
    assert [int(frame[0, 0, 0]) for frame in frames[4]] == [2, 3, 4]
    assert history_tier(1) == "single"
    assert history_tier(2) == "motion"
    assert stack_history_frames([images[2], images[3]], 3)[:, :, -3:].mean() == 3


def test_history_model_roundtrip_and_warm_start(tmp_path):
    model = SmallActorCritic(
        input_height=36, input_width=48, channels=8, history_frames=2)
    image = _input_tensor(batch=1, channels=6, height=36, width=48)
    aux = torch.zeros(1, 2 + N_ACTIONS)
    with torch.inference_mode():
        logits, value = model(image, aux)
    assert logits.shape == (1, N_ACTIONS)
    assert value.shape == (1,)

    path = save_checkpoint(tmp_path / "motion.pt", model)
    loaded, payload = load_checkpoint(path)
    assert loaded.history_frames == 2
    assert loaded.input_channels == 6
    assert payload["tier"] == "motion"
    with torch.inference_mode():
        again = loaded.policy_logits(image, aux)
    assert torch.allclose(logits, again, atol=1e-6)

    single = SmallActorCritic(
        input_height=36, input_width=48, channels=8, history_frames=1)
    upgraded = inflate_history_model(single, 2)
    assert upgraded.history_frames == 2
    assert upgraded.input_channels == 6
    assert torch.allclose(
        upgraded.conv[0].weight[:, -3:, :, :],
        single.conv[0].weight,
    )
    assert torch.count_nonzero(upgraded.conv[0].weight[:, :-3, :, :]) == 0


def test_bc_motion_tier_reconstructs_history():
    rng = np.random.default_rng(12)
    count = 12
    images = rng.integers(0, 256, size=(count, 36, 48, 3), dtype=np.uint8)
    episode = Episode(
        images=images,
        aux=np.zeros((count, 2 + N_ACTIONS), dtype=np.float32),
        actions=np.full(count, ACTION_INDEX["left"], dtype=np.int64),
        rewards=np.zeros(count, dtype=np.float32),
        dones=np.zeros(count, dtype=bool),
        metadata={"source": "expert"},
    )
    model, report = train_behavior_cloning(
        [episode],
        config=BCConfig(
            epochs=1, batch_size=4, validation_split=0.0,
            threads=1, history_frames=2),
        log=lambda _message: None,
    )
    assert model.history_frames == 2
    assert model.input_channels == 6
    assert report["history_frames"] == 2
    assert report["input_channels"] == 6


def test_ppo_update_reports_each_epoch():
    model = SmallActorCritic(
        input_height=36, input_width=48, channels=8, history_frames=1)
    trainer = PPOTrainer(
        model, PPOConfig(epochs=2, minibatch_size=4, seed=2))
    image = np.zeros((36, 48, 3), dtype=np.uint8)
    aux = np.zeros(2 + N_ACTIONS, dtype=np.float32)
    buffer = RolloutBuffer()
    for i in range(8):
        buffer.add(image, aux, i % N_ACTIONS, -1.0, 0.1, 0.2, i == 7)
    buffer.compute_gae(0.0, gamma=0.99, gae_lambda=0.95)
    epochs = []
    stats = trainer.update(buffer, on_epoch=epochs.append)
    assert [int(item["epoch"]) for item in epochs] == [1, 2]
    assert all(np.isfinite(item["policy_loss"]) for item in epochs)
    assert stats["steps"] == 8.0


def test_rl_session_temporal_history_records_six_channel_images(tmp_path):
    import time as _time
    from bot.rl.config import DEFAULT_RL_CONFIG
    from bot.rl.runtime import RlCombatSession

    io = SimpleNamespace(
        key_down=lambda key: None,
        key_up=lambda key: None,
        tap=lambda key, duration=0.0, settle=0.0: None,
    )
    model = SmallActorCritic(
        input_height=72, input_width=96, channels=8, history_frames=2)
    checkpoint = save_checkpoint(tmp_path / "motion.pt", model, mode="balanced")
    record_dir = tmp_path / "rollout"
    session = RlCombatSession(
        policy_path=checkpoint, config=DEFAULT_RL_CONFIG, io=io,
        mode="balanced", record_dir=record_dir, deterministic=False,
        threads=1, log=lambda _message: None,
    )
    frame = np.zeros((DEFAULT_RL_CONFIG.crop_height,
                      DEFAULT_RL_CONFIG.crop_width, 3), dtype=np.uint8)
    player = (DEFAULT_RL_CONFIG.crop_width / 2,
              DEFAULT_RL_CONFIG.crop_height / 2
              - DEFAULT_RL_CONFIG.player_y_offset)
    obs1 = SimpleNamespace(player=player, hp=100, mp=100, exp=10.0)
    obs2 = SimpleNamespace(player=player, hp=99, mp=95, exp=10.4)
    assert session.choose_action(frame, obs1) is not None
    session.begin_step(obs2, _time.time() + 0.1)
    assert session.choose_action(frame, obs2) is not None
    session.end_episode()
    session.close()
    episodes = [load_episode(p) for p in record_dir.glob("episode_*.npz")]
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode.images.shape[-1] == 6
    assert episode.metadata["history_frames"] == 2
    assert episode.metadata["history_tier"] == "motion"
    assert episode.metadata["input_channels"] == 6


def test_rl_session_debug_status_includes_history_frames(tmp_path):
    import time as _time
    from bot.rl.config import DEFAULT_RL_CONFIG
    from bot.rl.runtime import RlCombatSession

    io = SimpleNamespace(
        key_down=lambda key: None,
        key_up=lambda key: None,
        tap=lambda key, duration=0.0, settle=0.0: None,
    )
    model = SmallActorCritic(history_frames=2)
    checkpoint = save_checkpoint(tmp_path / "motion.pt", model, mode="balanced")
    debug_dir = tmp_path / "debug"
    session = RlCombatSession(
        policy_path=checkpoint, config=DEFAULT_RL_CONFIG, io=io,
        mode="balanced", record_dir=None, deterministic=False,
        debug_dir=debug_dir, threads=1, log=lambda _message: None,
    )
    frame = np.zeros((DEFAULT_RL_CONFIG.crop_height,
                      DEFAULT_RL_CONFIG.crop_width, 3), dtype=np.uint8)
    player = (DEFAULT_RL_CONFIG.crop_width / 2,
              DEFAULT_RL_CONFIG.crop_height / 2
              - DEFAULT_RL_CONFIG.player_y_offset)
    obs = SimpleNamespace(player=player, hp=100, mp=100, exp=10.0)
    assert session.choose_action(frame, obs) is not None
    session.begin_step(obs, _time.time() + 0.1)
    assert session.choose_action(frame, obs) is not None
    session.end_episode()
    session.close()
    status = json.loads(
        (debug_dir / "rollout_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "done"
    assert status["stage"] == "live_rollout"
    assert status["input"]["history_frames"] == 2
    assert status["input"]["history_tier"] == "motion"
    assert len(status["frames"]) == 2
    assert any(item["path"].endswith("rollout_1.png")
               for item in status["frames"])


def test_rl_session_fast_history_capture_uses_interval(tmp_path):
    from bot.rl.config import RlConfig
    from bot.rl.runtime import RlCombatSession

    class CaptureIO:
        def __init__(self):
            self.captures = 0
            self.key_events = []

        def key_down(self, key):
            self.key_events.append(("down", key))

        def key_up(self, key):
            self.key_events.append(("up", key))

        def tap(self, key, duration=0.0, settle=0.0):
            self.key_events.append(("tap", key))

        def capture(self, focus=False):
            self.captures += 1
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            image[:, :, 0] = 40 + self.captures * 20
            return image

    config = RlConfig(history_interval=0.01)
    io = CaptureIO()
    model = SmallActorCritic(history_frames=2)
    checkpoint = save_checkpoint(tmp_path / "motion.pt", model, mode="balanced")
    session = RlCombatSession(
        policy_path=checkpoint, config=config, io=io, mode="balanced",
        record_dir=None, deterministic=False, threads=1,
        target_analyzer=lambda _frame, _name: (2, 1),
        log=lambda _message: None,
    )
    frame = np.zeros((config.crop_height, config.crop_width, 3), dtype=np.uint8)
    player = (config.crop_width / 2,
              config.crop_height / 2 - config.player_y_offset)
    obs = SimpleNamespace(player=player, hp=100, mp=100, exp=10.0)
    decision = session.choose_action(frame, obs)
    assert decision is not None
    assert decision.targets_reassessed is True
    assert decision.targets_in_range == 2
    assert decision.face_direction == 1
    assert io.captures == 2
    assert len(session._history_images) == 2
    assert session.pending is not None
    assert session.pending["image"].shape[-1] == 6
    assert session.pending["targets_in_range"] == 2
    assert session._history_deltas
    session.end_episode()
    session.close()


def test_dashboard_snapshot_contains_rewards_and_status(tmp_path):
    from scripts.rl_dashboard import build_snapshot

    runtime = tmp_path / "runtime"
    frames = runtime / "frames"
    frames.mkdir(parents=True)
    (frames / "sample.png").write_bytes(b"not-a-real-image")
    training = runtime / "training_status.json"
    training.write_text(json.dumps({
        "kind": "training",
        "stage": "BC",
        "status": "running",
        "updated_at": "2026-12-19T12:00:00",
        "input": {
            "crop_width": 640, "crop_height": 480,
            "input_width": 96, "input_height": 72,
            "input_channels": 6, "history_frames": 2,
            "history_tier": "motion",
        },
        "frames": [{"label": "current",
                    "path": "frames/sample.png"}],
    }), encoding="utf-8")
    rollout = runtime / "rollout_status.json"
    rollout.write_text(json.dumps({
        "kind": "rollout", "stage": "live_rollout", "status": "done",
    }), encoding="utf-8")
    snapshot = build_snapshot(training, rollout)
    assert snapshot["current"] == "training"
    assert snapshot["training"]["frames"][0]["url"].startswith(
        "/frame/training/")
    terms = snapshot["rewards"]["terms"]
    assert len(terms) == 16
    assert {item["key"] for item in terms} == {
        "hp_loss", "low_hp_penalty", "exp_gain", "time", "level_up", "death",
        "no_kill_grace", "no_kill_rate", "no_kill_accel",
        "engage_bonus", "clean_engage_bonus", "clean_kill_bonus",
        "whiff_penalty", "move_cost", "pickup_bonus",
        "occlusion_pickup_bonus",
    }
    balanced = next(m for m in snapshot["rewards"]["modes"]
                    if m["name"] == "balanced")
    assert balanced["weights"]["hp_loss"] == 0.8
