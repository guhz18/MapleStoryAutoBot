"""Train a behavior-cloning warm-start policy from local-image expert crops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bot.rl.actions import ACTION_NAMES
from bot.rl.bc import BCConfig, train_behavior_cloning
from bot.rl.config import DEFAULT_RL_CONFIG
from bot.rl.data import load_episodes
from bot.rl.model import SmallActorCritic, save_checkpoint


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
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    episodes = load_episodes(args.dataset)
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 2
    if args.model_in:
        from bot.rl.model import load_checkpoint
        model, payload = load_checkpoint(args.model_in)
        model.train()
    else:
        model = None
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
        ),
    )
    first = episodes[0]
    metadata = first.metadata
    output = Path(args.output)
    payload_meta = {
        "source": "bc",
        "dataset": [str(Path(p)) for p in args.dataset],
        "report": report,
        "action_names": list(ACTION_NAMES),
    }
    save_checkpoint(
        output, model, mode=args.mode,
        rl_config={
            "input_height": int(first.images.shape[1]),
            "input_width": int(first.images.shape[2]),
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
    print("wrote", output)
    print("best validation accuracy", report["best_val_acc"])
    print("report", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
