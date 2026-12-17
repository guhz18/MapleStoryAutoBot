"""Small CPU actor-critic network for local-image combat decisions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bot.rl.actions import ACTION_NAMES, N_ACTIONS

MODEL_FORMAT = "msab-rl-model-v1"


class SmallActorCritic(nn.Module):
    """A compact shared-trunk CNN with categorical policy and scalar critic."""

    def __init__(self, n_actions: int = N_ACTIONS,
                 aux_dim: int = 2 + N_ACTIONS,
                 input_height: int = 72, input_width: int = 96,
                 channels: int = 16):
        super().__init__()
        if n_actions <= 0 or aux_dim <= 0:
            raise ValueError("n_actions and aux_dim must be positive")
        self.n_actions = int(n_actions)
        self.aux_dim = int(aux_dim)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.channels = int(channels)
        c = self.channels
        self.conv = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1),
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
            raise ValueError("image tensor must be (batch, 3, height, width)")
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
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError("image must be HWC or NHWC RGB")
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
    if tuple(payload.get("action_names", ())) != ACTION_NAMES:
        raise ValueError("checkpoint action map does not match this code")
    model = SmallActorCritic(
        n_actions=int(payload["n_actions"]),
        aux_dim=int(payload["aux_dim"]),
        input_height=int(payload["input_height"]),
        input_width=int(payload["input_width"]),
        channels=int(payload.get("channels", 16)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload
