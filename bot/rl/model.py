"""Small CPU actor-critic network for local-image combat decisions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bot.rl.actions import ACTION_NAMES, ACTION_PRIOR_BASES, N_ACTIONS
from bot.rl.history import history_tier

MODEL_FORMAT = "msab-rl-model-v1"


class SmallActorCritic(nn.Module):
    """A compact shared-trunk CNN with categorical policy and scalar critic."""

    def __init__(self, n_actions: int = N_ACTIONS,
                 aux_dim: int = 2 + N_ACTIONS,
                 input_height: int = 72, input_width: int = 96,
                 channels: int = 16,
                 input_channels: int | None = None,
                 history_frames: int | None = None):
        super().__init__()
        if n_actions <= 0 or aux_dim <= 0:
            raise ValueError("n_actions and aux_dim must be positive")
        if history_frames is None:
            if input_channels is None:
                history_frames = 1
            else:
                if int(input_channels) % 3:
                    raise ValueError("input_channels must be a multiple of 3")
                history_frames = max(1, int(input_channels) // 3)
        history_frames = int(history_frames)
        if history_frames < 1:
            raise ValueError("history_frames must be at least 1")
        if input_channels is None:
            input_channels = 3 * history_frames
        input_channels = int(input_channels)
        if input_channels != 3 * history_frames:
            raise ValueError("input_channels must equal 3 * history_frames")
        self.n_actions = int(n_actions)
        self.aux_dim = int(aux_dim)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.channels = int(channels)
        self.input_channels = input_channels
        self.history_frames = history_frames
        c = self.channels
        self.conv = nn.Sequential(
            nn.Conv2d(self.input_channels, c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 4)),
        )
        flat_dim = (c * 2) * 3 * 4
        self.trunk = nn.Sequential(
            nn.Linear(flat_dim + self.aux_dim, 128),
            nn.ReLU(inplace=True),
        )
        self.actor = nn.Linear(128, self.n_actions)
        self.critic = nn.Linear(128, 1)

    def forward(self, image: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 4:
            raise ValueError(
                "image tensor must be (batch, %d, height, width)"
                % self.input_channels)
        if int(image.shape[1]) != self.input_channels:
            raise ValueError(
                "image tensor has %d channels but this tier needs %d "
                "(history_frames=%d)"
                % (int(image.shape[1]), self.input_channels, self.history_frames))
        if aux.ndim != 2:
            raise ValueError("aux tensor must be (batch, aux_dim)")
        features = self.conv(image).flatten(1)
        features = torch.cat((features, aux), dim=1)
        hidden = self.trunk(features)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def act(self, image: torch.Tensor, aux: torch.Tensor, *,
            deterministic: bool = False) -> tuple[int, float, float]:
        """Sample one action; return ``(action, log_prob, value)``."""
        with torch.inference_mode():
            logits, value = self.forward(image, aux)
            log_probs = torch.log_softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = torch.exp(log_probs)
                action = int(torch.multinomial(probs, num_samples=1).item())
            log_prob = float(log_probs[0, action].item())
            return action, log_prob, float(value[0].item())

    def policy_logits(self, image: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        logits, _value = self.forward(image, aux)
        return logits

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def image_to_tensor(image: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] <= 0:
        raise ValueError("image must be HWC or NHWC with one or more channels")
    tensor = torch.from_numpy(arr.astype(np.float32) / 255.0)
    tensor = tensor.permute(0, 3, 1, 2).contiguous()
    return tensor.to(device)


def aux_to_tensor(aux: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    arr = np.asarray(aux, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError("aux must be a vector or batch of vectors")
    return torch.from_numpy(arr).to(device)


def save_checkpoint(path: str | Path, model: SmallActorCritic, *,
                    mode: str | None = None,
                    rl_config: dict[str, Any] | None = None,
                    metadata: dict[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": MODEL_FORMAT,
        "state_dict": model.state_dict(),
        "n_actions": model.n_actions,
        "aux_dim": model.aux_dim,
        "input_height": model.input_height,
        "input_width": model.input_width,
        "input_channels": model.input_channels,
        "history_frames": model.history_frames,
        "tier": history_tier(model.history_frames),
        "channels": model.channels,
        "action_names": list(ACTION_NAMES),
        "mode": mode,
        "rl_config": dict(rl_config or {}),
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(path: str | Path, *,
                    device: str | torch.device = "cpu") -> tuple[SmallActorCritic, dict[str, Any]]:
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != MODEL_FORMAT:
        raise ValueError("not a supported RL combat checkpoint")
    stored_names = tuple(payload.get("action_names", ()))
    expand_actions = stored_names != ACTION_NAMES
    if expand_actions:
        # Older checkpoints predate the compound (jump+Up, jump+attack,
        # pickup-while-moving) action rows.  They are still excellent
        # image/HP/M P encoders, so warm-start rather than throw them away:
        # keep every old row and initialize each new combo from the average
        # of its component actions.  Reject genuinely different action maps.
        if (not stored_names
                or tuple(ACTION_NAMES[:len(stored_names)]) != stored_names
                or len(stored_names) != int(payload.get("n_actions", -1))):
            raise ValueError("checkpoint action map does not match this code")
    state_dict = payload.get("state_dict", {})
    first_conv = state_dict.get("conv.0.weight") if isinstance(state_dict, dict) else None
    stored_channels = payload.get("input_channels")
    if stored_channels is None and first_conv is not None:
        stored_channels = int(first_conv.shape[1])
    input_channels = int(stored_channels or 3)
    history_frames = int(payload.get(
        "history_frames", max(1, input_channels // 3)))
    model = SmallActorCritic(
        n_actions=int(payload["n_actions"]),
        aux_dim=int(payload["aux_dim"]),
        input_height=int(payload["input_height"]),
        input_width=int(payload["input_width"]),
        channels=int(payload.get("channels", 16)),
        input_channels=input_channels,
        history_frames=history_frames,
    )
    if expand_actions:
        old_n = int(payload["n_actions"])
        old_aux = int(payload["aux_dim"])
        if old_aux != 2 + old_n:
            raise ValueError(
                "checkpoint auxiliary dimension does not match its old action map")
        old_state = payload.get("state_dict", {})
        if "trunk.0.weight" not in old_state or "actor.weight" not in old_state:
            raise ValueError("checkpoint has no compatible action head")
        upgraded = SmallActorCritic(
            n_actions=N_ACTIONS,
            aux_dim=2 + N_ACTIONS,
            input_height=int(payload["input_height"]),
            input_width=int(payload["input_width"]),
            channels=int(payload.get("channels", 16)),
            input_channels=input_channels,
            history_frames=history_frames,
        )
        with torch.no_grad():
            old_sd = old_state
            new_sd = upgraded.state_dict()
            for name, old_value in old_sd.items():
                if name in ("trunk.0.weight", "actor.weight", "actor.bias"):
                    continue
                if name in new_sd and new_sd[name].shape == old_value.shape:
                    new_sd[name] = old_value.clone()
            old_trunk = old_sd["trunk.0.weight"]
            flat_dim = int(old_trunk.shape[1]) - old_aux
            if flat_dim <= 0:
                raise ValueError("checkpoint trunk has no image features")
            new_trunk = new_sd["trunk.0.weight"]
            new_trunk.zero_()
            new_trunk[:, :flat_dim] = old_trunk[:, :flat_dim]
            new_trunk[:, flat_dim:flat_dim + old_aux] = old_trunk[
                :, flat_dim:flat_dim + old_aux]
            old_actor_w = old_sd["actor.weight"]
            old_actor_b = old_sd["actor.bias"]
            new_actor_w = new_sd["actor.weight"]
            new_actor_b = new_sd["actor.bias"]
            new_actor_w[:old_n] = old_actor_w[:old_n]
            new_actor_b[:old_n] = old_actor_b[:old_n]
            old_name_index = {name: i for i, name in enumerate(stored_names)}
            for index in range(old_n, N_ACTIONS):
                bases = [
                    old_name_index[base]
                    for base in ACTION_PRIOR_BASES.get(ACTION_NAMES[index], ())
                    if base in old_name_index
                ]
                if not bases:
                    continue
                new_actor_w[index] = old_actor_w[bases].mean(dim=0)
                new_actor_b[index] = old_actor_b[bases].mean()
        upgraded.load_state_dict(new_sd)
        upgraded.to(device)
        upgraded.eval()
        migrated_payload = dict(payload)
        migrated_payload["action_names"] = list(ACTION_NAMES)
        migrated_payload["n_actions"] = N_ACTIONS
        migrated_payload["aux_dim"] = 2 + N_ACTIONS
        migrated_payload["action_space_migrated_from"] = list(stored_names)
        return upgraded, migrated_payload
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def inflate_history_model(model: SmallActorCritic,
                          history_frames: int) -> SmallActorCritic:
    """Warm-start a motion tier from a single-frame checkpoint.

    The old RGB kernels are copied into the newest-frame (last) slice and
    earlier history slices start at zero.  Only the first convolution changes
    shape; all other weights are preserved.
    """
    target = int(history_frames)
    if target < 1:
        raise ValueError("history_frames must be at least 1")
    if model.history_frames == target:
        return model
    if model.history_frames != 1:
        raise ValueError(
            "a model with %d history frames cannot be inflated to %d"
            % (model.history_frames, target))
    if target == 1:
        return model
    upgraded = SmallActorCritic(
        n_actions=model.n_actions,
        aux_dim=model.aux_dim,
        input_height=model.input_height,
        input_width=model.input_width,
        channels=model.channels,
        history_frames=target,
    )
    old_state = model.state_dict()
    new_state = upgraded.state_dict()
    for name, old_value in old_state.items():
        if name == "conv.0.weight":
            # History slices must start at zero so the upgraded policy
            # initially behaves exactly like the single-frame checkpoint.
            target_value = torch.zeros_like(new_state[name])
            target_value[:, -3:, :, :] = old_value
            new_state[name] = target_value
        else:
            new_state[name] = old_value.clone()
    upgraded.load_state_dict(new_state)
    upgraded.to(next(model.parameters()).device)
    return upgraded
