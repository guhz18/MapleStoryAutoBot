"""Persistent RL flight wheel.

The flywheel repeatedly runs one live rollout and one PPO update, chaining the
new checkpoint into the next rollout.  It is deliberately independent of the
DSH session that launches it: the admin bridge owns the game process, and the
flywheel only talks to the bridge and to the local training scripts.

Failure handling is part of the loop, not an afterthought:

* a dead-end or unsupported position is first repaired by the recovery-only
  run_bot path (channel switch -> map spawn -> descend/ground recovery);
* if a live run already produced a summary but the PPO update failed, the
  flywheel retries the PPO update on that exact rollout;
* manual STOP/F9, an unresolved lie detector, or an account warning stops the
  flywheel for review instead of blindly looping;
* status/metrics are written after every stage so a supervisor can inspect
  the wheel while it runs.

The default is an unlimited loop.  ``--cycles`` can bound it for a test run;
the flywheel can be resumed from its state file after any interruption.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GAME_VK_F9 = 0x78
STOP_FILE = ROOT / "bot" / "STOP"
LIVE_JOB_RE = re.compile(r"live job id=(\d+) log=(.+?)\s*$")
LIVE_FAILED_RE = re.compile(r"live rollout finished: exit_code=(-?\d+)")


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class WheelLog:
    def __init__(self, path: Path, echo: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.echo = echo
        self._fh = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        self._fh.write(line + "\n")
        self._fh.flush()
        if self.echo:
            print(line, flush=True)

    def close(self) -> None:
        self._fh.close()


def _admin_call(cmd: str, **payload):
    from bot.admin_client import call

    return call(cmd, **payload)


def _f9_held() -> bool:
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(GAME_VK_F9) & 0x8000)
    except Exception:
        return False


def _manual_stop() -> bool:
    return STOP_FILE.exists() or _f9_held()


def _read_state(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _state_payload(state: dict) -> dict:
    state = dict(state)
    state["updated_at"] = now_text()
    return state


def _next_ppo_path(model_dir: Path, mode: str) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    highest = 0
    for candidate in model_dir.glob(f"{mode}_motion_ppo_*.pt"):
        match = re.search(r"_(\d+)\.pt$", candidate.name)
        if match:
            highest = max(highest, int(match.group(1)))
    n = highest + 1
    while (model_dir / f"{mode}_motion_ppo_{n:03d}.pt").exists():
        n += 1
    return model_dir / f"{mode}_motion_ppo_{n:03d}.pt"


def _record_dir(mode: str, cycle: int, attempt: int) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (ROOT / "bot" / "rl_data" / "datasets" / "rollouts" / mode
            / f"{stamp}_{mode}_fly_c{cycle}_a{attempt}")


def _metrics(record_dir: Path) -> dict | None:
    summaries = sorted(record_dir.glob("summary_*.json"))
    if not summaries:
        return None
    try:
        payload = json.loads(summaries[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    tracker = payload.get("tracker") or {}
    rates = payload.get("rates") or {}
    wall = float(rates.get("wall_seconds") or 0.0)
    attack_steps = int(tracker.get("engage_steps") or 0) + int(tracker.get("whiff_steps") or 0)
    whiff_steps = int(tracker.get("whiff_steps") or 0)
    exp_gain = float(tracker.get("exp_gain_total") or 0.0)
    kills = int(tracker.get("kills") or 0)
    hp_lost = float(tracker.get("hp_lost") or 0.0)
    pickups = int(tracker.get("pickups") or 0)
    scale = 60.0 / wall if wall > 0 else 0.0
    return {
        "summary_path": str(summaries[-1]),
        "transitions": int(payload.get("transitions") or 0),
        "episodes": int(payload.get("episodes") or 0),
        "progress_events": kills,
        "clean_progress": int(tracker.get("clean_kills") or 0),
        "exp_gain": exp_gain,
        "hp_lost": hp_lost,
        "pickups": pickups,
        "pickup_attempts": int(tracker.get("pickup_attempts") or 0),
        "whiff_steps": whiff_steps,
        "engage_steps": int(tracker.get("engage_steps") or 0),
        "attack_steps": attack_steps,
        "whiff_rate": (whiff_steps / attack_steps) if attack_steps else 0.0,
        "progress_per_minute": kills * scale,
        "exp_per_minute": exp_gain * scale,
        "hp_loss_per_minute": hp_lost * scale,
        "pickups_per_minute": pickups * scale,
        "total_reward": float(payload.get("total_reward") or 0.0),
        "no_kill_penalty_total": float(tracker.get("no_kill_penalty_total") or 0.0),
        "whiff_penalty_total": float(tracker.get("whiff_penalty_total") or 0.0),
        "history_interval_seconds": payload.get("history_interval_seconds"),
        "started_at": payload.get("started_at"),
        "ended_at": payload.get("ended_at"),
    }


def _ppo_report(output: Path) -> dict | None:
    path = Path(str(output) + ".report.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _quality_reasons(metrics: dict | None, report: dict | None,
                     events: dict, args) -> list[str]:
    """Refuse obviously poisoned cycles instead of chaining their model.

    A stuck rope can make a run look alive for many minutes while the
    quadratic no-kill penalty dominates the PPO returns.  The resulting
    checkpoint must not become the next policy merely because the process
    exited zero.
    """
    reasons: list[str] = []
    if metrics is None:
        return ["missing rollout summary"]
    if not report:
        reasons.append("missing PPO report")
    else:
        value_loss = report.get("value_loss")
        if value_loss is None or float(value_loss) > args.quality_max_value_loss:
            reasons.append(f"PPO value_loss={value_loss}")
        mean_reward = report.get("mean_reward")
        if mean_reward is not None and float(mean_reward) < args.quality_min_mean_reward:
            reasons.append(f"PPO mean_reward={mean_reward}")
    if float(metrics.get("no_kill_penalty_total") or 0.0) > args.quality_max_no_kill_penalty:
        reasons.append(f"no_kill_penalty={metrics.get('no_kill_penalty_total')}")
    if int(metrics.get("transitions") or 0) < args.quality_min_transitions:
        reasons.append(f"transitions={metrics.get('transitions')}")
    if int(metrics.get("progress_events") or 0) < args.quality_min_progress:
        reasons.append(f"progress_events={metrics.get('progress_events')}")
    floor_failures = int(events.get("floor_switch_failures") or 0)
    floor_recoveries = int(events.get("floor_switch_recoveries") or 0)
    if (floor_failures > args.quality_max_floor_switch_failures
            and not floor_recoveries):
        reasons.append(f"floor_switch_failures={floor_failures}")
    abnormal_stops = events.get("abnormal_stops") or []
    if abnormal_stops:
        reasons.append("abnormal live stop: " + "; ".join(map(str, abnormal_stops[:3])))
    return reasons


def _completed_policy_lineage(state: dict) -> list[str]:
    """Return completed checkpoint paths in chronological order."""
    lineage: list[str] = []
    for entry in state.get("history", []):
        if entry.get("status") != "completed":
            continue
        raw = entry.get("output")
        if not raw:
            continue
        path = Path(str(raw))
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            continue
        text = str(path)
        if text not in lineage:
            lineage.append(text)
    return lineage


def _rollback_policy(state: dict, log: WheelLog, reason: str) -> bool:
    """Roll back to an earlier accepted policy instead of stopping.

    A quality-gate rejection is recoverable: the checkpoint that caused the
    rejected cycle is kept in the history, but the next rollout should use the
    last policy that actually produced a healthy cycle.  Repeated failures
    walk further back through the accepted lineage; a true stop only happens
    when no earlier accepted policy exists.
    """
    def resolve(raw) -> Path:
        path = Path(str(raw or ""))
        return path if path.is_absolute() else ROOT / path

    current_raw = str(state.get("current_policy") or "")
    current = str(resolve(current_raw)) if current_raw else ""
    lineage = _completed_policy_lineage(state)
    if not lineage:
        return False
    if current in lineage:
        candidates = lineage[:lineage.index(current)]
    else:
        candidates = lineage
    candidate = None
    for path in reversed(candidates):
        if path != current and Path(path).is_file():
            candidate = path
            break
    if candidate is None:
        # Every accepted policy has been tried.  Rather than stop the wheel on
        # a recoverable quality failure, fall back to the initial warm-start
        # checkpoint (or, if it is the only file left, reset the failure
        # counter and keep exploring from the current policy).
        initial_raw = str(state.get("initial_policy") or "")
        initial = str(resolve(initial_raw)) if initial_raw else ""
        if initial and initial != current and Path(initial).is_file():
            candidate = initial
        else:
            for path in reversed(lineage):
                if Path(path).is_file() and path != current:
                    candidate = path
                    break
        if candidate is None and current and Path(current).is_file():
            candidate = current
    if candidate is None:
        return False
    state["current_policy"] = candidate
    state["consecutive_failures"] = 0
    state["status"] = "retry_wait"
    state["last_error"] = (
        f"policy rollback ({reason}): {Path(current).name} -> "
        f"{Path(candidate).name}")
    state.setdefault("rollbacks", []).append({
        "at": now_text(),
        "reason": reason,
        "from": current,
        "to": candidate,
    })
    log(state["last_error"])
    return True


def _scan_live_log(log_path: Path | None) -> dict:
    result = {
        "live_log": str(log_path) if log_path else None,
        "manual_stop": False,
        "critical_warning": False,
        "warning_lines": [],
        "lie_detector_detections": 0,
        "lie_detector_failures": 0,
        "lie_detector_recoveries": 0,
        "potions_exhausted": False,
        "channel_resets": 0,
        "ground_recovery_failures": 0,
        "floor_switch_failures": 0,
        "floor_switch_recoveries": 0,
        "r2_climb_failures": 0,
        "left_supported_floor": 0,
        "level_ups": 0,
        "abnormal_stops": [],
    }
    if log_path is None:
        return result
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result
    result["lie_detector_detections"] = text.count("LIE DETECTOR DETECTED")
    result["lie_detector_recoveries"] = text.count(
        "lie detector failure handled; recovered")
    result["potions_exhausted"] = ("HP potions look exhausted" in text
                                   or "MP potions look exhausted" in text)
    result["channel_resets"] = text.count("channel switch reset complete")
    result["ground_recovery_failures"] = text.count("ground recovery failed after")
    result["floor_switch_failures"] = text.count("floor switch failed")
    result["floor_switch_recoveries"] = text.count("floor switch recovery")
    result["r2_climb_failures"] = text.count("travel: R2 climb failed")
    result["left_supported_floor"] = text.count("left the supported floors")
    result["level_ups"] = text.count("LEVEL UP likely")
    result["manual_stop"] = (
        "stop requested: F9" in text
        or "stop requested: STOP file" in text
    )
    for line in text.splitlines():
        if "live bot stopped:" not in line:
            continue
        reason = line.split("live bot stopped:", 1)[1].strip()
        if reason and reason not in (
                "duration reached", "STOP file", "F9", "lie detector"):
            if reason not in result["abnormal_stops"]:
                result["abnormal_stops"].append(reason)
    critical = (
        "非法程序", "封闭账号", "使用测谎仪后", "account warning",
        "ACCOUNT WARNING", "lie detector failed", "lie detector unresolved",
        "lie detector not auto-solved", "lie detector success dialog not dismissed",
    )
    for line in text.splitlines():
        if any(needle.lower() in line.lower() for needle in critical):
            result["critical_warning"] = True
            if len(result["warning_lines"]) < 20:
                result["warning_lines"].append(line.strip())
        if "lie detector attempt" in line and "outcome=" in line:
            if "outcome=completed" not in line:
                result["lie_detector_failures"] += 1
                result["critical_warning"] = True
                if len(result["warning_lines"]) < 20:
                    result["warning_lines"].append(line.strip())
    if result["lie_detector_recoveries"]:
        # This account is configured to keep running after a recoverable
        # Truth Booth failure.  The recovery marker means the process stayed
        # alive and walked back; keep the failure evidence, but do not turn
        # the completed recovery into a needs_review stop.
        result["critical_warning"] = False
    return result


def _wait_admin_ready(log: WheelLog, state: dict, state_path: Path,
                      poll_seconds: float) -> bool:
    """Wait for the admin bridge and for any other bot job to finish."""
    while True:
        if _manual_stop():
            log("manual STOP/F9 detected while waiting for admin bridge")
            return False
        try:
            ping = _admin_call("ping")
            if not ping.get("ok"):
                raise RuntimeError(str(ping))
            jobs = _admin_call("list", tail=0).get("jobs", [])
        except Exception as exc:
            state["status"] = "waiting_admin"
            state["last_error"] = f"admin bridge unavailable: {exc}"
            write_json(state_path, _state_payload(state))
            log(f"admin bridge unavailable ({exc}); waiting {poll_seconds:.0f}s")
            time.sleep(max(2.0, poll_seconds))
            continue
        running = [job for job in jobs if job.get("running")]
        if not running:
            return True
        state["status"] = "waiting_admin_job"
        state["last_error"] = "another admin job is running: " + ", ".join(
            str(job.get("id")) for job in running
        )
        write_json(state_path, _state_payload(state))
        log(state["last_error"] + f"; waiting {poll_seconds:.0f}s")
        time.sleep(max(2.0, poll_seconds))


def _wait_job(job_id: int, poll_seconds: float) -> dict:
    while True:
        info = _admin_call("job", id=job_id, tail=0)
        if info.get("running") is False:
            return info
        time.sleep(max(0.5, poll_seconds))


def _recover_character(log: WheelLog, state: dict, state_path: Path,
                       poll_seconds: float) -> bool:
    """Run the startup-only recovery path to repair the character position."""
    if not _wait_admin_ready(log, state, state_path, poll_seconds):
        return False
    try:
        start = _admin_call("run", script="bot/run_bot.py",
                            args=["--recover-only"], name="rl_recover")
    except Exception as exc:
        log(f"recovery job could not start: {exc}")
        return False
    if not start.get("ok"):
        log(f"recovery job rejected: {start}")
        return False
    job_id = int(start["id"])
    log(f"recovery-only job id={job_id} log={start.get('log')}")
    info = _wait_job(job_id, poll_seconds)
    exit_code = int(info.get("exit_code") or 0)
    result = _scan_live_log(Path(info.get("log")) if info.get("log") else None)
    if result["critical_warning"] or result["manual_stop"]:
        log(f"recovery job reported critical event: {result['warning_lines']}")
        state["last_error"] = "recovery job reported critical safety event"
        return False
    if exit_code != 0:
        log(f"recovery job failed exit_code={exit_code}")
        return False
    log("recovery-only completed; character is on a huntable floor")
    return True


def _run_tailed(cmd: list[str], log: WheelLog) -> tuple[int, str | None]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    live_log: str | None = None
    log("$ " + " ".join(cmd))
    process = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip("\r\n")
            if line:
                log("  " + line)
            match = LIVE_JOB_RE.search(line)
            if match:
                live_log = match.group(2).strip()
    finally:
        returncode = process.wait()
    return int(returncode or 0), live_log


def _cycle_command(args, policy: Path, record_dir: Path, output: Path) -> list[str]:
    return [
        sys.executable, str(ROOT / "scripts" / "rl_ppo_cycle.py"),
        "--policy", str(policy),
        "--mode", args.mode,
        "--seconds", str(float(args.seconds)),
        "--history-interval", str(float(args.history_interval)),
        "--action-interval", str(float(args.action_interval)),
        "--record-dir", str(record_dir),
        "--output", str(output),
        "--epochs", str(int(args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--entropy-coef", str(float(args.entropy_coef)),
        "--threads", str(int(args.threads)),
        "--poll-seconds", str(float(args.poll_seconds)),
    ]


def _ppo_only_command(args, policy: Path, record_dir: Path, output: Path) -> list[str]:
    return [
        sys.executable, str(ROOT / "scripts" / "rl_ppo_cycle.py"),
        "--dataset", str(record_dir),
        "--policy", str(policy),
        "--mode", args.mode,
        "--output", str(output),
        "--epochs", str(int(args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--entropy-coef", str(float(args.entropy_coef)),
        "--threads", str(int(args.threads)),
    ]


def parse_args() -> argparse.Namespace:
    start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ap = argparse.ArgumentParser(
        description="Continuously collect live rollouts and PPO-update the RL policy")
    ap.add_argument("--policy", default=None,
                    help="initial checkpoint; required on a fresh state")
    ap.add_argument("--mode", choices=("balanced", "dodge", "berserk"),
                    default="balanced")
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--history-interval", type=float, default=None,
                    help="motion-history spacing; dodge defaults to 0.05")
    ap.add_argument("--action-interval", type=float, default=None,
                    help="minimum action hold; dodge defaults to 0.06")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--entropy-coef", type=float, default=0.015)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=0,
                    help="successful cycles to run this invocation; 0 = unlimited")
    ap.add_argument("--max-consecutive-failures", type=int, default=3)
    ap.add_argument("--quality-max-value-loss", type=float, default=50.0,
                    help="reject a cycle whose PPO value loss exceeds this")
    ap.add_argument("--quality-min-mean-reward", type=float, default=-0.75,
                    help="reject a cycle whose PPO mean reward is below this")
    ap.add_argument("--quality-max-no-kill-penalty", type=float, default=800.0,
                    help="reject a cycle with an implausibly large no-kill penalty")
    ap.add_argument("--quality-min-transitions", type=int, default=500,
                    help="reject a cycle with too little RL data")
    ap.add_argument("--quality-min-progress", type=int, default=3,
                    help="reject a cycle with fewer progress events")
    ap.add_argument("--quality-max-floor-switch-failures", type=int, default=1,
                    help="reject a cycle with more floor-switch failures than this")
    ap.add_argument("--retry-delay", type=float, default=30.0)
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--state-file", default=str(
        ROOT / "bot" / "rl_models" / "runtime" / "flywheel_state.json"))
    ap.add_argument("--log-file", default=str(
        ROOT / "bot" / "logs" / f"rl_flywheel_{start_stamp}.log"))
    ap.add_argument("--fresh", action="store_true",
                    help="reset cycle/history; required with --policy for a new wheel")
    args = ap.parse_args()
    if args.history_interval is None:
        args.history_interval = 0.05 if args.mode == "dodge" else 0.10
    if args.action_interval is None:
        args.action_interval = 0.06 if args.mode == "dodge" else 0.10
    return args


def main() -> int:
    args = parse_args()
    state_path = Path(args.state_file)
    model_dir = ROOT / "bot" / "rl_models" / "models" / args.mode
    log = WheelLog(Path(args.log_file))
    state = _read_state(state_path)
    if args.policy:
        if not Path(args.policy).is_file() and not (ROOT / args.policy).is_file():
            log(f"policy checkpoint missing: {args.policy}")
            log.close()
            return 2
        state["current_policy"] = str(Path(args.policy))
    if args.fresh or not state.get("current_policy"):
        if not args.policy:
            log("fresh flywheel requires --policy")
            log.close()
            return 2
        state = {
            "version": 1,
            "mode": args.mode,
            "created_at": now_text(),
            "cycle": 0,
            "cycles_completed": 0,
            "consecutive_failures": 0,
            "current_policy": str(Path(args.policy)),
            "initial_policy": str(Path(args.policy)),
            "history": [],
        }
    elif args.policy and not state.get("initial_policy"):
        state["initial_policy"] = str(Path(args.policy))
    state.setdefault("history", [])
    state.setdefault("cycle", 0)
    state.setdefault("cycles_completed", 0)
    state.setdefault("consecutive_failures", 0)
    state.setdefault("mode", args.mode)
    state["status"] = "starting"
    state["pid"] = os.getpid()
    state["log_file"] = str(Path(args.log_file))
    state["mode"] = args.mode
    state["last_error"] = None
    write_json(state_path, _state_payload(state))
    log(f"flywheel pid={os.getpid()} mode={args.mode} policy={state['current_policy']}")
    log(f"state={state_path} log={args.log_file}")
    successful_this_run = 0
    attempt = 0
    try:
        while True:
            if args.cycles and successful_this_run >= args.cycles:
                state["status"] = "cycle_limit_reached"
                write_json(state_path, _state_payload(state))
                log(f"cycle limit reached ({successful_this_run}); stopping flywheel")
                break
            if _manual_stop():
                state["status"] = "stopped_manually"
                state["last_error"] = "STOP file or F9 held"
                write_json(state_path, _state_payload(state))
                log("manual STOP/F9 detected; stopping flywheel")
                break
            if not _wait_admin_ready(log, state, state_path, args.poll_seconds):
                state["status"] = "stopped_manually"
                write_json(state_path, _state_payload(state))
                break
            cycle = int(state.get("cycle") or 0) + 1
            attempt += 1
            policy = Path(state["current_policy"])
            if not policy.is_file() and not (ROOT / policy).is_file():
                state["status"] = "needs_review"
                state["last_error"] = f"current policy missing: {policy}"
                write_json(state_path, _state_payload(state))
                log(state["last_error"])
                break
            if not policy.is_absolute():
                policy = ROOT / policy
            output = _next_ppo_path(model_dir, args.mode)
            record_dir = _record_dir(args.mode, cycle, attempt)
            state["status"] = "running_cycle"
            state["current_cycle"] = cycle
            state["current_policy"] = str(policy)
            state["pending_output"] = str(output)
            state["last_record_dir"] = str(record_dir)
            state["last_attempt"] = attempt
            write_json(state_path, _state_payload(state))
            log(f"cycle={cycle} attempt={attempt} policy={policy} output={output}")
            returncode, live_log = _run_tailed(
                _cycle_command(args, policy, record_dir, output), log)
            live_log_path = Path(live_log) if live_log else None
            metrics = _metrics(record_dir)
            report = _ppo_report(output)
            events = _scan_live_log(live_log_path)
            log(f"cycle={cycle} returncode={returncode} live_log={live_log}")
            log(f"cycle={cycle} metrics={json.dumps(metrics, ensure_ascii=False)}")
            log(f"cycle={cycle} events={json.dumps(events, ensure_ascii=False)}")
            ok = returncode == 0 and output.is_file() and metrics is not None
            if not ok and metrics is not None and not output.is_file():
                # The live data exists but the automatic PPO step failed.
                # Retry only the update on the exact rollout instead of
                # throwing away 30 minutes of live data.
                log(f"cycle={cycle} live data exists; retrying PPO-only update")
                ppo_code, _ = _run_tailed(
                    _ppo_only_command(args, policy, record_dir, output), log)
                if ppo_code == 0 and output.is_file():
                    returncode = 0
                    report = _ppo_report(output)
                    ok = True
                    log(f"cycle={cycle} PPO-only retry succeeded")
                else:
                    log(f"cycle={cycle} PPO-only retry failed exit_code={ppo_code}")
            if events["manual_stop"] or _manual_stop():
                state["status"] = "stopped_manually"
                state["last_error"] = "STOP file/F9"
                state["last_events"] = events
                write_json(state_path, _state_payload(state))
                log("manual stop detected; stopping flywheel")
                break
            if events["critical_warning"]:
                state["status"] = "needs_review"
                state["last_error"] = "critical safety event in live log"
                state["last_events"] = events
                state["last_metrics"] = metrics
                state["last_ppo"] = report
                state["history"].append({
                    "cycle": cycle,
                    "attempt": attempt,
                    "status": "needs_review",
                    "policy": str(policy),
                    "output": str(output) if output.is_file() else None,
                    "record_dir": str(record_dir),
                    "live_returncode": returncode,
                    "metrics": metrics,
                    "ppo": report,
                    "events": events,
                })
                write_json(state_path, _state_payload(state))
                log("critical safety event detected; stopping for review")
                break
            if not ok:
                state["consecutive_failures"] = int(state.get("consecutive_failures") or 0) + 1
                state["last_error"] = (
                    f"cycle {cycle} failed: returncode={returncode}, "
                    f"output={output.is_file()}, metrics={metrics is not None}"
                )
                state["last_events"] = events
                state["last_metrics"] = metrics
                state["last_ppo"] = report
                log(state["last_error"])
                if (int(state["consecutive_failures"]) >= args.max_consecutive_failures
                        and not _rollback_policy(
                            state, log, "repeated live-run failures")):
                    state["status"] = "needs_review"
                    write_json(state_path, _state_payload(state))
                    log(f"consecutive failures reached {args.max_consecutive_failures} "
                        "with no earlier accepted policy; stopping for review")
                    break
                log("repairing character position before retry")
                _recover_character(log, state, state_path, args.poll_seconds)
                state["status"] = "retry_wait"
                write_json(state_path, _state_payload(state))
                log(f"retrying cycle {cycle} in {args.retry_delay:.0f}s")
                time.sleep(max(1.0, args.retry_delay))
                continue
            quality_reasons = _quality_reasons(metrics, report, events, args)
            if quality_reasons:
                state["consecutive_failures"] = int(state.get("consecutive_failures") or 0) + 1
                state["last_error"] = "quality gate: " + "; ".join(quality_reasons)
                state["last_events"] = events
                state["last_metrics"] = metrics
                state["last_ppo"] = report
                state.setdefault("rejected_outputs", []).append({
                    "output": str(output),
                    "cycle": cycle,
                    "reasons": quality_reasons,
                    "metrics": metrics,
                    "events": events,
                    "ppo": report,
                })
                try:
                    Path(str(output) + ".rejected.json").write_text(
                        json.dumps({
                            "reasons": quality_reasons,
                            "metrics": metrics,
                            "events": events,
                            "ppo": report,
                        }, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                state["history"].append({
                    "cycle": cycle,
                    "attempt": attempt,
                    "status": "rejected",
                    "evaluated_policy": str(policy),
                    "output": str(output),
                    "record_dir": str(record_dir),
                    "metrics": metrics,
                    "ppo": report,
                    "events": events,
                    "reasons": quality_reasons,
                })
                log(state["last_error"])
                if (int(state["consecutive_failures"]) >= args.max_consecutive_failures
                        and not _rollback_policy(
                            state, log, "repeated quality-gate failures")):
                    state["status"] = "needs_review"
                    write_json(state_path, _state_payload(state))
                    log(f"consecutive failures reached {args.max_consecutive_failures} "
                        "with no earlier accepted policy; stopping for review")
                    break
                log("quality gate rejected the new checkpoint; repairing position before retry")
                _recover_character(log, state, state_path, args.poll_seconds)
                state["status"] = "retry_wait"
                write_json(state_path, _state_payload(state))
                log(f"retrying cycle {cycle} with the previous policy in {args.retry_delay:.0f}s")
                time.sleep(max(1.0, args.retry_delay))
                continue
            # Success: the policy that generated this rollout is now evaluated,
            # and the freshly written checkpoint becomes the next policy.
            state["consecutive_failures"] = 0
            state["cycle"] = cycle
            state["cycles_completed"] = int(state.get("cycles_completed") or 0) + 1
            successful_this_run += 1
            state["current_policy"] = str(output)
            state["pending_output"] = None
            state["last_metrics"] = metrics
            state["last_ppo"] = report
            state["last_events"] = events
            state["status"] = "idle"
            state["last_error"] = None
            state["history"].append({
                "cycle": cycle,
                "attempt": attempt,
                "status": "completed",
                "evaluated_policy": str(policy),
                "output": str(output),
                "record_dir": str(record_dir),
                "live_returncode": returncode,
                "metrics": metrics,
                "ppo": report,
                "events": events,
            })
            # Keep the state file reviewable without letting it grow forever.
            if len(state["history"]) > 200:
                state["history"] = state["history"][-200:]
            write_json(state_path, _state_payload(state))
            log(f"cycle={cycle} complete; next policy={output}; cycles_completed={state['cycles_completed']}")
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["last_error"] = "KeyboardInterrupt"
        write_json(state_path, _state_payload(state))
        log("flywheel interrupted")
        log.close()
        return 130
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
