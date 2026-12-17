"""PPO update from recorded live RL rollouts (CPU-friendly)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bot.rl.data import load_episodes
from bot.rl.model import load_checkpoint, save_checkpoint
from bot.rl.ppo import PPOConfig, PPOTrainer, buffer_from_episodes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=("dodge", "berserk", "balanced"), default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    episodes = load_episodes(args.dataset)
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 2
    modes = sorted({str(e.metadata.get("mode")) for e in episodes
                    if e.metadata.get("mode")})
    if args.mode:
        episodes = [e for e in episodes
                    if not e.metadata.get("mode") or e.metadata.get("mode") == args.mode]
        if not episodes:
            print("no episodes match requested mode", file=sys.stderr)
            return 2
        mode = args.mode
    elif len(modes) == 1:
        mode = modes[0]
    elif not modes:
        mode = "balanced"
    else:
        print("dataset has mixed RL modes; pass --mode", file=sys.stderr)
        return 2
    if modes and mode not in modes:
        print("requested mode not present in dataset", file=sys.stderr)
        return 2

    model, payload = load_checkpoint(args.model)
    buffer = buffer_from_episodes(episodes)
    if buffer.images:
        height, width = buffer.images[0].shape[:2]
        if (height, width) != (model.input_height, model.input_width):
            print("dataset image size does not match model input", file=sys.stderr)
            return 2
    trainer = PPOTrainer(
        model,
        PPOConfig(
            clip_ratio=args.clip,
            epochs=args.epochs,
            minibatch_size=args.batch_size,
            learning_rate=args.lr,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            seed=args.seed,
        ),
    )
    stats = trainer.update(buffer)
    stats["dataset_episodes"] = len(episodes)
    stats["mean_reward"] = float(sum(e.rewards.sum() for e in episodes) / len(buffer))
    output = Path(args.output)
    metadata = dict(payload.get("metadata") or {})
    metadata["last_ppo"] = stats
    metadata["dataset"] = [str(Path(p)) for p in args.dataset]
    save_checkpoint(
        output, model, mode=mode,
        rl_config={
            "input_height": model.input_height,
            "input_width": model.input_width,
            "crop_width": episodes[0].metadata.get(
                "crop_width", payload.get("rl_config", {}).get("crop_width", 640)),
            "crop_height": episodes[0].metadata.get(
                "crop_height", payload.get("rl_config", {}).get("crop_height", 480)),
            "player_y_offset": episodes[0].metadata.get(
                "player_y_offset", payload.get("rl_config", {}).get("player_y_offset", 70)),
        },
        metadata=metadata,
    )
    report_path = output.with_suffix(output.suffix + ".report.json")
    report_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print("wrote", output)
    print("stats", stats)
    print("report", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
