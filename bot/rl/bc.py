"""Behavior-cloning warm-start for the local-image RL policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from bot.rl.actions import ACTION_INDEX, N_ACTIONS
from bot.rl.data import Episode
from bot.rl.history import (history_input_channels, history_tier,
                            stack_episode_history)
from bot.rl.model import SmallActorCritic, aux_to_tensor, image_to_tensor


@dataclass
class BCConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 3e-4
    validation_split: float = 0.1
    seed: int = 0
    threads: int = 4
    label_smoothing: float = 0.02
    entropy_coef: float = 0.002
    pickup_single_fraction: float = 0.0
    history_frames: int = 1


def _stack_episodes(episodes: Sequence[Episode],
                    history_frames: int = 1
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not episodes:
        raise ValueError("no episodes supplied for behavior cloning")
    count = max(1, int(history_frames))
    target_channels = history_input_channels(count)
    image_parts: list[np.ndarray] = []
    for episode in episodes:
        raw = np.asarray(episode.images, dtype=np.uint8)
        if raw.ndim != 4:
            raise ValueError("episode images must be (N, H, W, C)")
        if raw.shape[3] == 3:
            if count > 1:
                raw = stack_episode_history(raw, episode.dones, count)
        elif raw.shape[3] != target_channels:
            raise ValueError(
                "episode images have %d channels but history_frames=%d needs "
                "%d (or raw RGB for reconstruction)"
                % (raw.shape[3], count, target_channels))
        image_parts.append(raw)
    images = np.concatenate(image_parts, axis=0)
    aux = np.concatenate([np.asarray(e.aux, dtype=np.float32) for e in episodes], axis=0)
    actions = np.concatenate(
        [np.asarray(e.actions, dtype=np.int64) for e in episodes], axis=0)
    if not (images.shape[0] == aux.shape[0] == actions.shape[0]):
        raise ValueError("episode arrays have mismatched lengths")
    valid = (actions >= 0) & (actions < N_ACTIONS)
    if not bool(valid.all()):
        images = images[valid]
        aux = aux[valid]
        actions = actions[valid]
    if images.shape[0] == 0:
        raise ValueError("no valid RGB actions in the episode set")
    return images, aux, actions


def train_behavior_cloning(episodes: Sequence[Episode], *,
                           config: BCConfig | None = None,
                           model: SmallActorCritic | None = None,
                           log: Callable[[str], None] = print,
                           on_epoch: Callable[[dict[str, Any]], None] | None = None
                           ) -> tuple[SmallActorCritic, dict[str, Any]]:
    """Fit the actor with cross-entropy on recorded expert decisions."""
    cfg = config or BCConfig()
    torch.set_num_threads(max(1, int(cfg.threads)))
    history_frames = (
        model.history_frames if model is not None
        else max(1, int(cfg.history_frames))
    )
    images, aux, actions = _stack_episodes(
        episodes, history_frames=history_frames)
    if cfg.pickup_single_fraction > 0.0:
        # Legacy pickup demonstrations always ended in a Z burst.  Both
        # single-Z and burst are valid low-level pickup outputs, so seed the
        # rarer single class from a deterministic fraction of the burst
        # labels.  RL reward then decides which execution is preferable.
        rng_aug = np.random.default_rng(cfg.seed + 17)
        burst_mask = actions == ACTION_INDEX["pickup_burst"]
        choose_single = rng_aug.random(len(actions)) < float(
            cfg.pickup_single_fraction)
        actions = actions.copy()
        actions[burst_mask & choose_single] = ACTION_INDEX["pickup"]
    n, height, width, channels = images.shape
    if channels != history_input_channels(history_frames):
        raise ValueError(
            "behavior-cloning images have %d channels but history_frames=%d "
            "needs %d"
            % (channels, history_frames, history_input_channels(history_frames)))
    if model is None:
        model = SmallActorCritic(
            input_height=height, input_width=width,
            history_frames=history_frames)
    else:
        if (model.input_height, model.input_width) != (height, width):
            raise ValueError("base model input size does not match the dataset")
        if model.input_channels != channels:
            raise ValueError(
                "base model expects %d input channels but the dataset provides "
                "%d" % (model.input_channels, channels))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    order = np.arange(n)
    rng.shuffle(order)
    n_val = 0
    if 0.0 < cfg.validation_split < 1.0 and n >= 10:
        n_val = max(1, int(round(n * cfg.validation_split)))
    val_idx = order[:n_val] if n_val else np.zeros(0, dtype=np.int64)
    train_idx = order[n_val:] if n_val else order

    class_counts = np.bincount(actions, minlength=N_ACTIONS)
    log("RL BC dataset: %d examples, %d train, %d validation; actions=%s"
        % (n, len(train_idx), len(val_idx),
           {i: int(c) for i, c in enumerate(class_counts) if c}))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_acc = -1.0
    history: list[dict[str, float]] = []

    def evaluate(indices: np.ndarray) -> tuple[float, float]:
        if len(indices) == 0:
            return 0.0, 0.0
        model.eval()
        losses = []
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(indices), cfg.batch_size):
                batch = indices[start:start + cfg.batch_size]
                img_t = image_to_tensor(images[batch])
                aux_t = aux_to_tensor(aux[batch])
                labels = torch.from_numpy(actions[batch])
                logits, _value = model(img_t, aux_t)
                loss = F.cross_entropy(logits, labels)
                losses.append(float(loss.item()))
                correct += int((logits.argmax(dim=-1) == labels).sum().item())
        return float(np.mean(losses)), correct / len(indices)

    for epoch in range(max(1, int(cfg.epochs))):
        model.train()
        perm = rng.permutation(train_idx)
        total_loss = 0.0
        total_correct = 0
        batches = 0
        for start in range(0, len(perm), cfg.batch_size):
            batch = perm[start:start + cfg.batch_size]
            img_t = image_to_tensor(images[batch])
            aux_t = aux_to_tensor(aux[batch])
            labels = torch.from_numpy(actions[batch])
            logits, _value = model(img_t, aux_t)
            loss = F.cross_entropy(
                logits, labels, label_smoothing=cfg.label_smoothing)
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss = loss - cfg.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            batches += 1
        val_loss, val_acc = evaluate(val_idx)
        record = {
            "epoch": float(epoch + 1),
            "train_loss": total_loss / max(1, batches),
            "train_acc": total_correct / max(1, len(perm)),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(record)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
            log("RL BC epoch %d/%d train_loss=%.4f train_acc=%.3f "
                "val_loss=%.4f val_acc=%.3f"
                % (epoch + 1, cfg.epochs, record["train_loss"],
                   record["train_acc"], val_loss, val_acc))
        if on_epoch is not None:
            on_epoch(record)
    model.load_state_dict(best_state)
    model.eval()
    report = {
        "examples": int(n),
        "train_examples": int(len(train_idx)),
        "val_examples": int(len(val_idx)),
        "history_frames": int(history_frames),
        "input_channels": int(channels),
        "tier": history_tier(history_frames),
        "action_counts": {str(i): int(c) for i, c in enumerate(class_counts) if c},
        "best_val_acc": float(best_val_acc),
        "pickup_single_fraction": float(cfg.pickup_single_fraction),
        "history": history,
    }
    return model, report
