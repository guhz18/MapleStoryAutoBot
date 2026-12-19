"""Train a behavior-cloning warm-start policy from local-image expert crops."""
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

from bot.rl.actions import ACTION_NAMES
from bot.rl.bc import BCConfig, train_behavior_cloning
from bot.rl.config import DEFAULT_RL_CONFIG
from bot.rl.config import RlConfig
from bot.rl.data import load_episodes
from bot.rl.debug import (StatusWriter, frame_entries_from_sample,
                          input_payload)
from bot.rl.history import history_input_channels, history_tier
from bot.rl.model import (SmallActorCritic, inflate_history_model,
                          load_checkpoint, save_checkpoint)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--model-in", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=("dodge", "berserk", "balanced"), default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--validation-split", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--entropy-coef", type=float, default=0.002)
    ap.add_argument("--pickup-single-fraction", type=float, default=0.0,
                    help="seed this fraction of legacy pickup-burst labels as "
                         "single-Z pickups (e.g. 0.5)")
    ap.add_argument("--history-frames", type=int, default=None,
                    help="1 = existing single-frame tier; 2+ = motion tier "
                         "using consecutive recorded decision frames")
    ap.add_argument("--status-file", default=str(
        ROOT / "bot" / "rl_models" / "runtime" / "training_status.json"),
        help="debug dashboard status JSON; empty disables")
    ap.add_argument("--no-status", action="store_true",
                    help="do not write the debug dashboard status")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    episodes = load_episodes(args.dataset)
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 2
    first = episodes[0]
    metadata = first.metadata
    data_channels = int(first.images.shape[3]) if first.images.ndim == 4 else 0
    if args.model_in:
        model, _payload = load_checkpoint(args.model_in)
        if args.history_frames is not None:
            requested = int(args.history_frames)
            if requested != model.history_frames:
                if model.history_frames == 1 and requested > 1:
                    model = inflate_history_model(model, requested)
                    print("upgraded single-frame model to motion tier with %d "
                          "history frames" % requested)
                else:
                    raise SystemExit(
                        "model tier has %d history frames; requested %d"
                        % (model.history_frames, requested))
        model.train()
        history_frames = int(model.history_frames)
    else:
        if args.history_frames is not None:
            history_frames = max(1, int(args.history_frames))
        elif data_channels > 3 and data_channels % 3 == 0:
            history_frames = data_channels // 3
        else:
            history_frames = 1
        model = None
    if model is not None:
        if (model.input_height, model.input_width) != (
                int(first.images.shape[1]), int(first.images.shape[2])):
            raise SystemExit("base model input size does not match the dataset")
        if data_channels not in (3, model.input_channels):
            raise SystemExit(
                "dataset has %d image channels but model expects %d "
                "(pass a matching --history-frames/model tier)"
                % (data_channels, model.input_channels))
    else:
        expected = history_input_channels(history_frames)
        if data_channels not in (3, expected):
            raise SystemExit(
                "dataset has %d image channels but history_frames=%d needs "
                "%d (or single RGB frames for reconstruction)"
                % (data_channels, history_frames, expected))

    debug_dir = None
    writer = None
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.no_status and args.status_file:
        status_path = Path(args.status_file)
        debug_dir = status_path.parent
        mode_hint = args.mode or str(metadata.get("mode") or "")
        # Ensure a model object exists before describing the input.
        if model is None:
            model = SmallActorCritic(
                input_height=int(first.images.shape[1]),
                input_width=int(first.images.shape[2]),
                history_frames=history_frames,
            )
        crop_config = RlConfig(
            crop_width=int(metadata.get("crop_width",
                                        DEFAULT_RL_CONFIG.crop_width)),
            crop_height=int(metadata.get("crop_height",
                                         DEFAULT_RL_CONFIG.crop_height)),
            input_width=model.input_width,
            input_height=model.input_height,
            player_y_offset=int(metadata.get(
                "player_y_offset", DEFAULT_RL_CONFIG.player_y_offset)),
            action_interval=float(metadata.get(
                "action_interval", DEFAULT_RL_CONFIG.action_interval)),
            history_interval=float(metadata.get(
                "history_interval_target_seconds", 0.0)),
        )
        frames = frame_entries_from_sample(
            first, model.history_frames, debug_dir, "training_" + run_id)
        try:
            writer = StatusWriter(
                status_path,
                kind="training",
                stage="BC",
                run_id=run_id,
                stage_label="behavior cloning warm-start",
                output=args.output,
                model_in=args.model_in,
                mode=mode_hint,
                dataset=[str(Path(p)) for p in args.dataset],
                total_epochs=int(args.epochs),
                epoch=0,
                metrics={},
                history=[],
                frames=frames,
                input=input_payload(
                    model, crop_config,
                    history_frames=model.history_frames,
                    interval_note=(
                        "offline BC input: history frames are consecutive "
                        "recorded decision frames; episode v1 files do not "
                        "store per-step timestamps"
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

    try:
        model, report = train_behavior_cloning(
            episodes,
            model=model,
            config=BCConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                validation_split=args.validation_split,
                threads=args.threads,
                label_smoothing=args.label_smoothing,
                entropy_coef=args.entropy_coef,
                pickup_single_fraction=float(args.pickup_single_fraction),
                history_frames=(model.history_frames if model is not None
                                else history_frames),
            ),
            on_epoch=on_epoch,
        )
    except Exception as exc:
        if writer is not None:
            writer.finish(status="error", error=(
                "%s: %s" % (type(exc).__name__, exc)))
        raise

    output = Path(args.output)
    payload_meta = {
        "source": "bc",
        "dataset": [str(Path(p)) for p in args.dataset],
        "report": report,
        "action_names": list(ACTION_NAMES),
        "history_frames": model.history_frames,
        "history_tier": history_tier(model.history_frames),
    }
    save_checkpoint(
        output, model, mode=args.mode,
        rl_config={
            "input_height": int(first.images.shape[1]),
            "input_width": int(first.images.shape[2]),
            "input_channels": model.input_channels,
            "history_frames": model.history_frames,
            "history_tier": history_tier(model.history_frames),
            "history_interval_target_seconds": float(metadata.get(
                "history_interval_target_seconds", 0.0)),
            "crop_width": int(metadata.get("crop_width", DEFAULT_RL_CONFIG.crop_width)),
            "crop_height": int(metadata.get("crop_height", DEFAULT_RL_CONFIG.crop_height)),
            "player_y_offset": int(metadata.get("player_y_offset",
                                                DEFAULT_RL_CONFIG.player_y_offset)),
        },
        metadata=payload_meta,
    )
    report_path = output.with_suffix(output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    if writer is not None:
        last = report.get("history", [{}])[-1] if report.get("history") else {}
        writer.finish(
            epoch=int(last.get("epoch", args.epochs)),
            metrics=dict(last),
            history=report.get("history", []),
            report=str(report_path),
            output=str(output),
            history_frames=model.history_frames,
            history_tier=history_tier(model.history_frames),
            best_val_acc=report.get("best_val_acc"),
        )
    print("wrote", output)
    print("best validation accuracy", report["best_val_acc"])
    print("report", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
