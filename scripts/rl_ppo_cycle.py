"""One-command live-rollout + PPO-update cycle.

The live collection is submitted through the existing elevated admin bridge
(which deliberately only launches ``bot/run_bot.py``).  The PPO update then
runs as a normal local Python process.  This is the trainer-facing helper;
it does not change the legacy bot path.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    ap = argparse.ArgumentParser(
        description="Collect one live RL rollout, then run PPO on that rollout")
    ap.add_argument("--policy", required=True,
                    help="checkpoint used for rollouts (and PPO initialization)")
    ap.add_argument("--mode", choices=("balanced", "dodge", "berserk"),
                    default="balanced")
    ap.add_argument("--seconds", type=float, default=1800.0,
                    help="live rollout duration")
    ap.add_argument("--history-interval", type=float, default=None,
                    help="motion-history capture spacing in seconds; 0 uses "
                         "the previous decision frames; dodge defaults to 0.05")
    ap.add_argument("--action-interval", type=float, default=None,
                    help="minimum RL action hold in seconds; dodge defaults to 0.06")
    ap.add_argument("--dataset", default=None,
                    help="train only from an existing rollout directory; "
                         "skip live collection")
    ap.add_argument("--record-dir", default=None,
                    help="rollout output directory (default under "
                         "bot/rl_data/datasets/rollouts/<mode>/)")
    ap.add_argument("--output", default=None,
                    help="output PPO checkpoint")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--entropy-coef", type=float, default=0.015)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--settings", default=str(ROOT / "bot" / "tuning.json"))
    ap.add_argument("--keybinds", default=str(ROOT / "bot" / "keybinds.json"))
    ap.add_argument("--debug-dir", default=str(
        ROOT / "bot" / "rl_models" / "runtime"))
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--skip-train", action="store_true",
                    help="collect rollouts but do not run the PPO update")
    ap.add_argument("--train-partial", action="store_true",
                    help="run PPO even if the live job exited non-zero")
    args = ap.parse_args()
    if args.history_interval is None:
        args.history_interval = 0.05 if args.mode == "dodge" else 0.10
    if args.action_interval is None:
        args.action_interval = 0.06 if args.mode == "dodge" else 0.10
    return args


def _repo_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _run_bot_args(args: argparse.Namespace, record_dir: Path) -> list[str]:
    result = [
        "--settings", str(_repo_path(args.settings)),
        "--keybinds", str(_repo_path(args.keybinds)),
        "--no-humanize",
        "--seconds", str(float(args.seconds)),
        "--rl-policy", str(_repo_path(args.policy)),
        "--rl-mode", args.mode,
        "--rl-record-dir", str(record_dir),
        "--rl-history-interval", str(float(args.history_interval)),
        "--rl-interval", str(float(args.action_interval)),
        "--rl-threads", str(int(args.threads)),
        "--rl-debug-dir", str(_repo_path(args.debug_dir)),
    ]
    return result


def _wait_for_job(job_id: int, poll_seconds: float) -> dict:
    from bot.admin_client import call

    last_note = 0
    while True:
        info = call("job", id=job_id, tail=0)
        if info.get("running") is False:
            return info
        now = time.time()
        if now - last_note >= 30.0:
            print("live rollout still running: job=%s elapsed=%.0fs"
                  % (job_id, max(0.0, now - float(info.get("started", now)))),
                  flush=True)
            last_note = now
        time.sleep(max(0.5, float(poll_seconds)))


def main() -> int:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    record_dir = (_repo_path(args.record_dir) if args.record_dir
                  else ROOT / "bot" / "rl_data" / "datasets" / "rollouts"
                  / args.mode / (stamp + "_motion_ppo"))
    output = (_repo_path(args.output) if args.output
              else ROOT / "bot" / "rl_models" / "models" / args.mode
              / ("%s_motion_pickup_%s.pt" % (args.mode, stamp)))

    if args.dataset is None:
        from bot.admin_client import call

        try:
            ping = call("ping")
        except Exception as exc:
            print("admin bridge unavailable: %s" % exc, file=sys.stderr)
            print("start the normal control panel or admin bridge first",
                  file=sys.stderr)
            return 2
        if not ping.get("ok"):
            print("admin bridge unavailable: %s" % ping, file=sys.stderr)
            return 2
        if not _repo_path(args.policy).is_file():
            print("policy checkpoint missing: %s" % args.policy,
                  file=sys.stderr)
            return 2
        jobs = call("list", tail=0).get("jobs", [])
        running = [job for job in jobs if job.get("running")]
        if running:
            print("another admin job is already running: %s"
                  % ", ".join(str(job.get("id")) for job in running),
                  file=sys.stderr)
            return 2
        print("starting live rollout: %s" % record_dir, flush=True)
        run_args = _run_bot_args(args, record_dir)
        start = call("run", script="bot/run_bot.py", args=run_args,
                     name="rl_ppo_" + args.mode)
        if not start.get("ok"):
            print("failed to start live rollout: %s" % start, file=sys.stderr)
            return 2
        job_id = int(start["id"])
        print("live job id=%s log=%s" % (job_id, start.get("log")),
              flush=True)
        try:
            info = _wait_for_job(job_id, args.poll_seconds)
        except KeyboardInterrupt:
            print("interrupted; killing live job %s" % job_id, flush=True)
            call("kill", id=job_id)
            return 130
        print("live rollout finished: exit_code=%s"
              % info.get("exit_code"), flush=True)
        if int(info.get("exit_code") or 0) != 0 and not args.train_partial:
            print("live job failed; rerun with --train-partial to train on "
                  "partial data if any was recorded", file=sys.stderr)
            return 2
        if args.skip_train:
            print("rollout data: %s" % record_dir)
            return 0
    else:
        record_dir = _repo_path(args.dataset)
        if not record_dir.exists():
            print("dataset directory missing: %s" % record_dir, file=sys.stderr)
            return 2
        if args.skip_train:
            print("dataset ready (training skipped): %s" % record_dir)
            return 0
        print("skipping live collection; PPO dataset=%s" % record_dir,
              flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    train_cmd = [
        sys.executable, str(ROOT / "scripts" / "rl_train.py"),
        "--dataset", str(record_dir),
        "--model", str(_repo_path(args.policy)),
        "--output", str(output),
        "--mode", args.mode,
        "--epochs", str(int(args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--entropy-coef", str(float(args.entropy_coef)),
        "--threads", str(int(args.threads)),
    ]
    print("starting PPO update: %s -> %s" % (record_dir, output), flush=True)
    result = subprocess.run(train_cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print("PPO update failed with exit code %s" % result.returncode,
              file=sys.stderr)
        return result.returncode
    print("PPO checkpoint: %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
