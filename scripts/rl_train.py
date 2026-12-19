"""PPO update from recorded live RL rollouts (CPU-friendly)."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bot.rl.data import load_episodes
from bot.rl.config import DEFAULT_RL_CONFIG, RlConfig
from bot.rl.debug import (StatusWriter, frame_entries_from_sample,
                          input_payload)
from bot.rl.history import history_tier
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
    ap.add_argument("--status-file", default=str(
        Path(__file__).resolve().parent.parent
        / "bot" / "rl_models" / "runtime" / "training_status.json"),
        help="debug dashboard status JSON; empty disables")
    ap.add_argument("--no-status", action="store_true",
                    help="do not write the debug dashboard status")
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
    expected_channels = int(model.input_channels)
    for episode in episodes:
        actual = int(episode.images.shape[3]) if episode.images.ndim == 4 else 0
        if actual != expected_channels:
            if expected_channels > 3 and actual == 3:
                print(
                    "PPO input mismatch: the checkpoint is a motion tier "
                    "(%d history frames) but this dataset has single-frame "
                    "images. Record new rollouts with the motion checkpoint; "
                    "BC can reconstruct history, PPO cannot because old "
                    "log-probs/values came from a different input."
                    % model.history_frames, file=sys.stderr)
            else:
                print(
                    "PPO input mismatch: checkpoint expects %d channels, "
                    "dataset has %d" % (expected_channels, actual),
                    file=sys.stderr)
            return 2
    buffer = buffer_from_episodes(episodes)
    if buffer.images:
        height, width = buffer.images[0].shape[:2]
        if (height, width) != (model.input_height, model.input_width):
            print("dataset image size does not match model input", file=sys.stderr)
            return 2
    debug_dir = None
    writer = None
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.no_status and args.status_file:
        status_path = Path(args.status_file)
        debug_dir = status_path.parent
        crop_config = RlConfig(
            crop_width=int(episodes[0].metadata.get(
                "crop_width", payload.get("rl_config", {}).get(
                    "crop_width", DEFAULT_RL_CONFIG.crop_width))),
            crop_height=int(episodes[0].metadata.get(
                "crop_height", payload.get("rl_config", {}).get(
                    "crop_height", DEFAULT_RL_CONFIG.crop_height))),
            input_width=model.input_width,
            input_height=model.input_height,
            player_y_offset=int(episodes[0].metadata.get(
                "player_y_offset", payload.get("rl_config", {}).get(
                    "player_y_offset", DEFAULT_RL_CONFIG.player_y_offset))),
            action_interval=float(episodes[0].metadata.get(
                "action_interval", DEFAULT_RL_CONFIG.action_interval)),
            history_interval=float(episodes[0].metadata.get(
                "history_interval_target_seconds",
                payload.get("rl_config", {}).get(
                    "history_interval_target_seconds", 0.0))),
        )
        frames = frame_entries_from_sample(
            episodes[0], model.history_frames, debug_dir,
            "training_" + run_id)
        try:
            writer = StatusWriter(
                status_path,
                kind="training",
                stage="PPO",
                run_id=run_id,
                stage_label="PPO policy update",
                output=args.output,
                model_in=args.model,
                mode=mode,
                dataset=[str(Path(p)) for p in args.dataset],
                total_epochs=int(args.epochs),
                epoch=0,
                metrics={},
                history=[],
                frames=frames,
                history_frames=model.history_frames,
                history_tier=history_tier(model.history_frames),
                input=input_payload(
                    model, crop_config,
                    history_frames=model.history_frames,
                    interval_note=(
                        "PPO input history frames come from the live policy; "
                        "episode v1 files do not store per-step timestamps; "
                        "the rollout panel shows the measured live cadence"
                    ),
                ),
            )
        except Exception as exc:
            print("debug status disabled: %s: %s"
                  % (type(exc).__name__, exc), file=sys.stderr)
            writer = None
            debug_dir = None
    epoch_history: list[dict] = []

    def on_epoch(record: dict) -> None:
        epoch_history.append(dict(record))
        if writer is not None:
            writer.update(
                epoch=int(record.get("epoch", 0)),
                metrics=dict(record),
                history=list(epoch_history),
            )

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
    try:
        stats = trainer.update(buffer, on_epoch=on_epoch)
    except Exception as exc:
        if writer is not None:
            writer.finish(status="error", error=(
                "%s: %s" % (type(exc).__name__, exc)))
        raise
    stats["dataset_episodes"] = len(episodes)
    stats["mean_reward"] = float(sum(e.rewards.sum() for e in episodes) / len(buffer))
    output = Path(args.output)
    metadata = dict(payload.get("metadata") or {})
    metadata["last_ppo"] = stats
    metadata["dataset"] = [str(Path(p)) for p in args.dataset]
    metadata["history_frames"] = model.history_frames
    metadata["history_tier"] = history_tier(model.history_frames)
    save_checkpoint(
        output, model, mode=mode,
        rl_config={
            "input_height": model.input_height,
            "input_width": model.input_width,
            "input_channels": model.input_channels,
            "history_frames": model.history_frames,
            "history_tier": history_tier(model.history_frames),
            "history_interval_target_seconds": float(
                episodes[0].metadata.get(
                    "history_interval_target_seconds",
                    payload.get("rl_config", {}).get(
                        "history_interval_target_seconds", 0.0))),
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
    if writer is not None:
        last = epoch_history[-1] if epoch_history else {}
        writer.finish(
            epoch=int(last.get("epoch", args.epochs)),
            metrics=dict(last),
            history=list(epoch_history),
            stats=stats,
            report=str(report_path),
            output=str(output),
            history_frames=model.history_frames,
            history_tier=history_tier(model.history_frames),
        )
    print("wrote", output)
    print("stats", stats)
    print("report", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
