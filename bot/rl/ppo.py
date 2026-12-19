"""Minimal CPU PPO trainer for discrete local-image combat policies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from bot.rl.model import SmallActorCritic, aux_to_tensor, image_to_tensor
from bot.rl.data import Episode


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    epochs: int = 4
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True
    seed: int = 0


class RolloutBuffer:
    """On-policy transition storage with lazy image normalization."""

    def __init__(self) -> None:
        self.images: list[np.ndarray] = []
        self.aux: list[np.ndarray] = []
        self.actions: list[int] = []
        self.logprobs: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.advantages = np.zeros(0, dtype=np.float32)
        self.returns = np.zeros(0, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, image: np.ndarray, aux: np.ndarray, action: int,
            logprob: float, value: float, reward: float, done: bool) -> None:
        self.images.append(np.asarray(image, dtype=np.uint8).copy())
        self.aux.append(np.asarray(aux, dtype=np.float32).copy())
        self.actions.append(int(action))
        self.logprobs.append(float(logprob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

    def compute_gae(self, last_value: float, *, gamma: float,
                    gae_lambda: float) -> None:
        n = len(self)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        next_value = float(last_value)
        for t in range(n - 1, -1, -1):
            if self.dones[t]:
                next_value = 0.0
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            gae = delta + gamma * gae_lambda * (1.0 - float(self.dones[t])) * gae
            advantages[t] = gae
            next_value = self.values[t]
        self.advantages = advantages
        self.returns = advantages + np.asarray(self.values, dtype=np.float32)


def observation_image_aux(obs: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(obs, tuple):
        if len(obs) >= 2:
            return np.asarray(obs[0]), np.asarray(obs[1], dtype=np.float32)
        raise ValueError("observation tuple must contain image and aux")
    return np.asarray(obs.image), np.asarray(obs.aux, dtype=np.float32)


class PPOTrainer:
    def __init__(self, model: SmallActorCritic, config: PPOConfig | None = None,
                 *, device: str | torch.device = "cpu"):
        self.model = model.to(device)
        self.config = config or PPOConfig()
        self.device = device
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate)
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

    def _tensor_pair(self, images: list[np.ndarray] | np.ndarray,
                     aux: list[np.ndarray] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(images, list):
            images_arr = np.stack(images, axis=0)
        else:
            images_arr = np.asarray(images)
        if isinstance(aux, list):
            aux_arr = np.stack(aux, axis=0)
        else:
            aux_arr = np.asarray(aux, dtype=np.float32)
        return image_to_tensor(images_arr, self.device), aux_to_tensor(aux_arr, self.device)

    def value_of(self, obs: Any) -> float:
        image, aux = observation_image_aux(obs)
        image_tensor, aux_tensor = self._tensor_pair([image], [aux])
        self.model.eval()
        with torch.inference_mode():
            _logits, value = self.model(image_tensor, aux_tensor)
        return float(value[0].item())

    def sample_action(self, obs: Any) -> tuple[int, float, float]:
        image, aux = observation_image_aux(obs)
        image_tensor, aux_tensor = self._tensor_pair([image], [aux])
        self.model.eval()
        return self.model.act(image_tensor, aux_tensor)

    def collect(self, env: Any, n_steps: int) -> RolloutBuffer:
        """Collect ``n_steps`` transitions using the current stochastic policy.

        The environment protocol is ``reset() -> observation`` and
        ``step(action) -> (next_observation, reward, done, info)``.  A
        transition is considered terminal when ``done`` is true; truncated
        rollouts are bootstrapped with the value of the final observation.
        """
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        buffer = RolloutBuffer()
        obs = env.reset()
        last_value = 0.0
        for idx in range(n_steps):
            action, logprob, value = self.sample_action(obs)
            next_obs, reward, done, _info = env.step(action)
            buffer.add(*observation_image_aux(obs), action, logprob, value,
                       float(reward), bool(done))
            if done:
                obs = env.reset()
                last_value = 0.0
            else:
                obs = next_obs
                if idx == n_steps - 1:
                    last_value = self.value_of(next_obs)
        buffer.compute_gae(last_value, gamma=self.config.gamma,
                           gae_lambda=self.config.gae_lambda)
        return buffer

    def update(self, buffer: RolloutBuffer, *,
               on_epoch: Callable[[dict[str, float]], None] | None = None
               ) -> dict[str, float]:
        if len(buffer) == 0:
            raise ValueError("empty rollout buffer")
        cfg = self.config
        images = np.stack(buffer.images, axis=0)
        aux = np.stack(buffer.aux, axis=0)
        actions = torch.as_tensor(buffer.actions, dtype=torch.long)
        old_logprobs = torch.as_tensor(buffer.logprobs, dtype=torch.float32)
        returns = torch.as_tensor(buffer.returns, dtype=torch.float32)
        advantages = torch.as_tensor(buffer.advantages, dtype=torch.float32)
        if cfg.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        n = len(buffer)
        batch_size = max(1, min(cfg.minibatch_size, n))
        index = np.arange(n)
        total_policy = total_value = total_entropy = 0.0
        updates = 0
        self.model.train()
        for epoch_index in range(max(1, cfg.epochs)):
            np.random.shuffle(index)
            epoch_policy = epoch_value = epoch_entropy = 0.0
            epoch_updates = 0
            for start in range(0, n, batch_size):
                batch = index[start:start + batch_size]
                image_tensor, aux_tensor = self._tensor_pair(
                    images[batch], aux[batch])
                action_t = actions[batch].to(self.device)
                old_logprob_t = old_logprobs[batch].to(self.device)
                return_t = returns[batch].to(self.device)
                advantage_t = advantages[batch].to(self.device)
                logits, values = self.model(image_tensor, aux_tensor)
                log_probs = torch.log_softmax(logits, dim=-1)
                new_logprob = log_probs.gather(1, action_t[:, None]).squeeze(1)
                ratio = torch.exp(new_logprob - old_logprob_t)
                surrogate_1 = ratio * advantage_t
                surrogate_2 = torch.clamp(
                    ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio
                ) * advantage_t
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                value_loss = F.mse_loss(values, return_t)
                entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                loss = (policy_loss + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                total_policy += float(policy_loss.item())
                total_value += float(value_loss.item())
                total_entropy += float(entropy.item())
                updates += 1
                epoch_policy += float(policy_loss.item())
                epoch_value += float(value_loss.item())
                epoch_entropy += float(entropy.item())
                epoch_updates += 1
            if on_epoch is not None:
                on_epoch({
                    "epoch": float(epoch_index + 1),
                    "policy_loss": epoch_policy / max(1, epoch_updates),
                    "value_loss": epoch_value / max(1, epoch_updates),
                    "entropy": epoch_entropy / max(1, epoch_updates),
                    "steps": float(n),
                })
        self.model.eval()
        return {
            "policy_loss": total_policy / max(1, updates),
            "value_loss": total_value / max(1, updates),
            "entropy": total_entropy / max(1, updates),
            "steps": float(n),
        }

    def train_iteration(self, env: Any, n_steps: int) -> dict[str, float]:
        buffer = self.collect(env, n_steps)
        stats = self.update(buffer)
        stats["mean_reward"] = float(np.mean(buffer.rewards))
        return stats


def buffer_from_episodes(episodes: list[Episode], *,
                         gamma: float = 0.99,
                         gae_lambda: float = 0.95) -> RolloutBuffer:
    """Rebuild a rollout buffer from recorded RL episodes.

    Episode files are treated as policy batches.  If an episode file does not
    end on a terminal flag, its last transition is cut at that batch boundary
    (there is no stored next observation to bootstrap from).
    """
    buffer = RolloutBuffer()
    modes: set[str] = set()
    for episode in episodes:
        if episode.logprobs is None or episode.values is None:
            raise ValueError("RL rollout episode is missing logprobs/values")
        mode = episode.metadata.get("mode")
        if mode:
            modes.add(str(mode))
        n = len(episode)
        image_shape = episode.images.shape[1:]
        for i in range(n):
            done = bool(episode.dones[i])
            if i == n - 1:
                done = True
            buffer.add(
                episode.images[i], episode.aux[i], int(episode.actions[i]),
                float(episode.logprobs[i]), float(episode.values[i]),
                float(episode.rewards[i]), done,
            )
    if not buffer.actions:
        raise ValueError("no RL transitions found")
    buffer.compute_gae(0.0, gamma=gamma, gae_lambda=gae_lambda)
    # Expose integrity checks to the caller.
    buffer.metadata = {  # type: ignore[attr-defined]
        "modes": sorted(modes),
        "inputs": len(buffer),
        "mean_reward": float(np.mean(buffer.rewards)),
    }
    return buffer
