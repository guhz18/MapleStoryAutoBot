"""Summarize RL expert/rollout datasets and session summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot.rl.actions import ACTION_NAMES
from bot.rl.data import iter_episode_paths, load_episode


def summarize_dataset(directory: Path) -> dict:
    paths = list(iter_episode_paths(directory))
    counts = np.zeros(len(ACTION_NAMES), dtype=np.int64)
    rewards = []
    modes = set()
    sources = set()
    samples = 0
    image_shape = None
    for path in paths:
        episode = load_episode(path)
        samples += len(episode)
        rewards.append(episode.rewards.astype(np.float64))
        for action in episode.actions:
            if 0 <= int(action) < len(counts):
                counts[int(action)] += 1
        if episode.metadata.get("mode"):
            modes.add(episode.metadata["mode"])
        if episode.metadata.get("source"):
            sources.add(episode.metadata["source"])
        image_shape = list(episode.images.shape[1:])
    summary_files = sorted(directory.glob("summary_*.json"))
    summary = {
        "directory": str(directory),
        "files": len(paths),
        "samples": samples,
        "image_shape": image_shape,
        "sources": sorted(sources),
        "modes": sorted(modes),
        "mean_reward": float(np.mean(np.concatenate(rewards))) if rewards else 0.0,
        "actions": {
            ACTION_NAMES[i]: int(counts[i])
            for i in range(len(ACTION_NAMES)) if counts[i]
        },
        "session_summaries": [],
    }
    for path in summary_files:
        try:
            summary["session_summaries"].append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directories", nargs="+")
    args = ap.parse_args()
    result = [summarize_dataset(Path(directory)) for directory in args.directories]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
