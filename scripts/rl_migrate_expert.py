"""Convert earlier expert action layouts to the current RL pickup action set."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot.rl.actions import ACTION_INDEX, ACTION_NAMES
from bot.rl.data import Episode, iter_episode_paths, load_episode, save_episode

OLD_ACTION_NAMES = (
    "noop", "left", "right", "up", "down", "jump", "drop",
    "attack_hold", "attack_tap", "skill_x_hold", "skill_x_tap",
    "skill_c_hold", "skill_c_tap", "pickup",
)
ACTION_ALIASES = {
    "noop": "noop",
    "left": "left", "right": "right", "up": "up", "down": "down",
    "jump": "jump",
    "attack_hold": "normal_attack_hold",
    "attack_tap": "normal_attack_tap",
    "skill_x_hold": "strong_attack_hold",
    "skill_x_tap": "strong_attack_tap",
    "skill_c_hold": "group_attack_hold",
    "skill_c_tap": "group_attack_tap",
    # The post-safety-redesign data used the newer attack names.
    "normal_attack_hold": "normal_attack_hold",
    "normal_attack_tap": "normal_attack_tap",
    "strong_attack_hold": "strong_attack_hold",
    "strong_attack_tap": "strong_attack_tap",
    "group_attack_hold": "group_attack_hold",
    "group_attack_tap": "group_attack_tap",
    # The legacy controller always sent a short Z burst.  The single-Z variant
    # is seeded by BC augmentation / RL exploration, not by these labels.
    "pickup": "pickup_burst",
    "drop": None,
}


def migrate(episode: Episode) -> tuple[Episode | None, int, int]:
    old_names = tuple(episode.metadata.get("action_names") or OLD_ACTION_NAMES)
    if len(old_names) != episode.aux.shape[1] - 2:
        old_names = OLD_ACTION_NAMES
    if len(old_names) != episode.aux.shape[1] - 2:
        raise ValueError(
            f"cannot infer old action layout: aux={episode.aux.shape}, "
            f"metadata actions={episode.metadata.get('action_names')}")
    kept: list[int] = []
    new_actions: list[int] = []
    new_aux: list[np.ndarray] = []
    prev_action = 0
    for index, old_action in enumerate(episode.actions.tolist()):
        old_id = int(old_action)
        if old_id < 0 or old_id >= len(old_names):
            continue
        new_name = ACTION_ALIASES.get(old_names[old_id])
        if new_name is None:
            continue
        kept.append(index)
        new_id = ACTION_INDEX[new_name]
        new_actions.append(new_id)
        aux = np.zeros(2 + len(ACTION_NAMES), dtype=np.float32)
        aux[:2] = episode.aux[index, :2]
        aux[2 + prev_action] = 1.0
        new_aux.append(aux)
        prev_action = new_id
    skipped = len(episode.actions) - len(kept)
    if not kept:
        return None, 0, skipped
    dones = episode.dones[np.asarray(kept, dtype=np.int64)].copy()
    dones[-1] = True
    metadata = dict(episode.metadata)
    metadata.update({
        "action_names": list(ACTION_NAMES),
        "source": "expert-migrated",
        "original_action_names": list(old_names),
        "migration": "current-pickup-action-v2",
    })
    result = Episode(
        images=episode.images[np.asarray(kept, dtype=np.int64)],
        aux=np.asarray(new_aux, dtype=np.float32),
        actions=np.asarray(new_actions, dtype=np.int64),
        rewards=episode.rewards[np.asarray(kept, dtype=np.int64)],
        dones=dones,
        metadata=metadata,
    )
    return result, len(kept), skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    source = Path(args.dataset)
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    total_kept = 0
    total_skipped = 0
    files = 0
    for path in iter_episode_paths(source):
        episode = load_episode(path)
        converted, kept, skipped = migrate(episode)
        total_kept += kept
        total_skipped += skipped
        if converted is None:
            continue
        save_episode(target / path.name, converted)
        files += 1
    print(
        f"migrated {files} file(s): {total_kept} samples kept, "
        f"{total_skipped} safety actions dropped; output={target}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
