"""Start/stop helpers for the RL flywheel shared by dashboard and CLI tools.

The game is controlled through the elevated admin bridge.  This module keeps
the dashboard's control endpoints deliberately small: it only launches the
existing ``scripts/rl_flywheel.py`` with validated modes/paths, and stops
training by terminating the flywheel/PPO processes plus their admin live
jobs.  It never touches the game client itself.
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MODES = ("balanced", "dodge", "berserk")
ACTIVE_STATUSES = frozenset({"starting", "running_cycle", "retry_wait"})

DEFAULT_RUNTIME_DIR = ROOT / "bot" / "rl_models" / "runtime"
DEFAULT_MODELS_DIR = ROOT / "bot" / "rl_models" / "models"
DEFAULT_LOGS_DIR = ROOT / "bot" / "logs"
STOP_FILE = ROOT / "bot" / "STOP"

_CONTROL_LOCK = threading.Lock()


def _json_read(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def state_path(mode: str, runtime_dir: str | Path | None = None) -> Path:
    base = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    return base / f"flywheel_{mode}_state.json"


def _state_mode(payload: dict, path: Path) -> str:
    mode = str(payload.get("mode") or "").strip().lower()
    if mode in MODES:
        return mode
    stem = path.stem
    for candidate in MODES:
        if candidate in stem:
            return candidate
    return "unknown"


def _pid_alive(pid: int | None) -> bool:
    try:
        pid = int(pid or 0)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return int(code.value) == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _kill_tree(pid: int) -> bool:
    if not _pid_alive(pid):
        return False
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10, check=False)
        else:
            os.kill(int(pid), signal.SIGTERM)
        return True
    except Exception:
        return False


def _admin_call(cmd: str, **payload: Any) -> dict:
    """Small local admin-bridge client with a short dashboard timeout."""
    token_path = ROOT / "bot" / "admin_token.txt"
    try:
        token = token_path.read_text(encoding="utf-8").strip()
        body = json.dumps({"cmd": cmd, **payload}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8766/rpc", data=body, method="POST",
            headers={"Content-Type": "application/json", "X-Token": token})
        with urllib.request.urlopen(req, timeout=4.0) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result if isinstance(result, dict) else {"ok": False}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _admin_live_jobs() -> tuple[list[dict], str | None]:
    result = _admin_call("list")
    if not result.get("ok"):
        return [], str(result.get("error") or "admin bridge unavailable")
    jobs = []
    for job in result.get("jobs") or []:
        name = str(job.get("name") or "")
        if (job.get("running") and
                (name.startswith("rl_ppo_") or name == "rl_recover")):
            jobs.append(job)
    return jobs, None


def _training_processes(*, include_live: bool = False) -> tuple[list[dict], str | None]:
    """Return matching Python training processes via Win32_Process."""
    if os.name != "nt":
        return [], None
    patterns = ["*rl_flywheel.py*", "*rl_ppo_cycle.py*"]
    if include_live:
        patterns.append("*run_bot.py*")
    clauses = " -or ".join(
        f"$_.CommandLine -like '{pattern}'" for pattern in patterns)
    extra = ""
    if include_live:
        extra = " -and ($_.CommandLine -like '*--rl-policy*' -or $_.CommandLine -like '*rl_flywheel.py*' -or $_.CommandLine -like '*rl_ppo_cycle.py*')"
    script = (
        "$ErrorActionPreference='SilentlyContinue';"
        "$p=Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and ("
        + clauses + ")" + extra + " } | Select-Object ProcessId,CommandLine;"
        "if ($p) { $p | ConvertTo-Json -Compress }"
    )
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=8, check=False,
            encoding="utf-8", errors="replace")
        text = (completed.stdout or "").strip()
        if not text:
            return [], None
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed = [parsed]
        processes = []
        for item in parsed or []:
            if not isinstance(item, dict):
                continue
            try:
                pid = int(item.get("ProcessId"))
            except (TypeError, ValueError):
                continue
            processes.append({"pid": pid,
                              "command_line": str(item.get("CommandLine") or "")})
        return processes, None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def _policy_catalog(models_dir: str | Path | None = None) -> list[dict]:
    base = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    if not base.is_dir():
        return []
    rows = []
    for path in base.rglob("*.pt"):
        if not path.is_file() or ".rejected" in path.name:
            continue
        try:
            stat = path.stat()
            try:
                relative = str(path.resolve().relative_to(ROOT.resolve()))
            except ValueError:
                relative = str(path.resolve())
            rows.append({
                "path": relative.replace("\\", "/"),
                "name": path.name,
                "mode": path.parent.name,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
            })
        except OSError:
            continue
    rows.sort(key=lambda row: row["mtime"], reverse=True)
    return rows


def policy_catalog(models_dir: str | Path | None = None) -> list[dict]:
    """Public policy checkpoint catalog for the dashboard control panel."""
    return _policy_catalog(models_dir)


def flywheel_summaries(runtime_dir: str | Path | None = None) -> list[dict]:
    runtime = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    summaries = []
    for mode in MODES:
        path = state_path(mode, runtime)
        payload = _json_read(path)
        if payload is None:
            summaries.append({
                "mode": mode,
                "state_file": str(path),
                "state_file_name": path.name,
                "status": "not_started",
                "active": False,
                "can_resume": False,
                "pid": None,
                "pid_alive": False,
            })
            continue
        pid = payload.get("pid")
        try:
            pid = int(pid) if pid is not None else None
        except (TypeError, ValueError):
            pid = None
        alive = _pid_alive(pid) if pid else False
        status = str(payload.get("status") or "unknown")
        active = status in ACTIVE_STATUSES and alive
        history = list(payload.get("history") or [])
        try:
            updated = datetime.fromtimestamp(path.stat().st_mtime).isoformat(
                timespec="seconds")
        except OSError:
            updated = None
        summaries.append({
            "mode": mode,
            "state_file": str(path),
            "state_file_name": path.name,
            "status": status,
            "active": bool(active),
            "can_resume": True,
            "pid": pid,
            "pid_alive": bool(alive),
            "current_cycle": payload.get("current_cycle", payload.get("cycle", 0)),
            "cycles_completed": payload.get("cycles_completed", 0),
            "consecutive_failures": payload.get("consecutive_failures", 0),
            "current_policy": payload.get("current_policy"),
            "pending_output": payload.get("pending_output"),
            "last_error": payload.get("last_error"),
            "log_file": payload.get("log_file"),
            "history_tail": history[-5:],
            "last_metrics": payload.get("last_metrics"),
            "last_events": payload.get("last_events"),
            "updated_at": updated,
        })
    return summaries


def _resolve_policy(policy: str, models_dir: Path) -> Path:
    path = Path(str(policy))
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    try:
        path.relative_to(models_dir.resolve())
    except ValueError as exc:
        raise ValueError("policy must live under the models directory") from exc
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError("policy checkpoint is missing or is not a .pt file")
    return path


def start_flywheel(
    *,
    mode: str,
    fresh: bool = False,
    policy: str | None = None,
    cycles: int = 0,
    runtime_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
) -> dict:
    """Launch one flywheel, refusing to fight an already-running trainer."""
    mode = str(mode).strip().lower()
    if mode not in MODES:
        raise ValueError("mode must be balanced, dodge, or berserk")
    try:
        cycles = int(cycles)
    except (TypeError, ValueError) as exc:
        raise ValueError("cycles must be a non-negative integer") from exc
    if cycles < 0 or cycles > 100000:
        raise ValueError("cycles must be between 0 and 100000")

    runtime = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    model_root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    log_root = Path(logs_dir) if logs_dir is not None else DEFAULT_LOGS_DIR
    target_state = state_path(mode, runtime)

    with _CONTROL_LOCK:
        processes, process_error = _training_processes()
        jobs, admin_error = _admin_live_jobs()
        active_states = [item for item in flywheel_summaries(runtime)
                         if item.get("active")]
        if processes or jobs or active_states:
            detail = []
            if processes:
                detail.append("flywheel/PPO process " +
                              ", ".join(str(item["pid"]) for item in processes[:4]))
            if jobs:
                detail.append("live job " +
                              ", ".join(str(item.get("id")) for item in jobs[:4]))
            if active_states:
                detail.append("active state " +
                              ", ".join(item["mode"] for item in active_states))
            raise RuntimeError("training already running: " + "; ".join(detail))
        if process_error:
            # The process scan is a secondary guard; state/admin checks still
            # protect against launching a second trainer.
            pass
        policy_path = None
        if fresh:
            if not policy:
                raise ValueError("a fresh training run requires a policy checkpoint")
            policy_path = _resolve_policy(str(policy), model_root)
        elif not target_state.is_file():
            raise ValueError(
                "no existing state file for this mode; choose fresh training")

        if STOP_FILE.exists():
            STOP_FILE.unlink()
        log_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_root / f"rl_flywheel_{mode}_{stamp}.log"
        launch_log = log_root / f"rl_flywheel_{mode}_{stamp}.launch.log"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "rl_flywheel.py"),
            "--mode", mode,
            "--state-file", str(target_state),
            "--log-file", str(log_file),
            "--cycles", str(cycles),
        ]
        if fresh:
            cmd += ["--fresh", "--policy", str(policy_path)]
        flags = 0
        if os.name == "nt":
            flags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) |
                     getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with launch_log.open("wb") as output:
                proc = subprocess.Popen(
                    cmd, cwd=str(ROOT), stdout=output,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=flags,
                    start_new_session=(os.name != "nt"))
        except Exception as exc:
            raise RuntimeError(f"could not launch flywheel: {exc}") from exc
        time.sleep(0.7)
        if proc.poll() is not None:
            try:
                tail = launch_log.read_text(
                    encoding="utf-8", errors="replace")[-1200:]
            except OSError:
                tail = ""
            raise RuntimeError(
                f"flywheel exited immediately (code={proc.returncode}): {tail}")
        return {
            "ok": True,
            "mode": mode,
            "fresh": bool(fresh),
            "policy": str(policy_path) if policy_path else None,
            "pid": int(proc.pid),
            "state_file": str(target_state),
            "log_file": str(log_file),
            "launch_log": str(launch_log),
            "cycles": cycles,
        }


def stop_flywheels(
    *,
    runtime_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
) -> dict:
    """Stop all active flywheels, their PPO children, and live admin jobs."""
    runtime = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    with _CONTROL_LOCK:
        STOP_FILE.write_text("stop requested from dashboard",
                             encoding="ascii", errors="ignore")
        processes, process_error = _training_processes(include_live=True)
        state_targets: list[int] = []
        for mode in MODES:
            payload = _json_read(state_path(mode, runtime))
            if not payload:
                continue
            try:
                pid = int(payload.get("pid"))
            except (TypeError, ValueError):
                continue
            if pid > 0 and _pid_alive(pid):
                state_targets.append(pid)
        known_pids = {int(item["pid"]) for item in processes}
        for pid in state_targets:
            if pid not in known_pids:
                processes.append({"pid": pid, "command_line": "state pid"})
                known_pids.add(pid)
        jobs, admin_error = _admin_live_jobs()
        killed_pids: list[int] = []
        for item in processes:
            if _kill_tree(int(item["pid"])):
                killed_pids.append(int(item["pid"]))
        killed_jobs: list[int] = []
        for job in jobs:
            try:
                job_id = int(job.get("id"))
            except (TypeError, ValueError):
                continue
            result = _admin_call("kill", id=job_id)
            if result.get("ok"):
                killed_jobs.append(job_id)

        remaining_processes: list[dict] = []
        remaining_jobs: list[dict] = []
        remaining_state_pids: list[int] = []
        for _ in range(20):
            time.sleep(0.25)
            remaining_processes, _ = _training_processes(include_live=True)
            remaining_jobs, _ = _admin_live_jobs()
            remaining_state_pids = [pid for pid in state_targets
                                    if _pid_alive(pid)]
            if (not remaining_processes and not remaining_jobs
                    and not remaining_state_pids):
                break

        # The state files are normally written by the flywheel itself.  A
        # hard stop can leave status=running_cycle, so mark just the active
        # states as stopped while preserving cycle/policy/history.
        stopped_modes = []
        for mode in MODES:
            path = state_path(mode, runtime)
            payload = _json_read(path)
            if not payload:
                continue
            if str(payload.get("status") or "") in ACTIVE_STATUSES:
                payload["status"] = "stopped_manually"
                payload["consecutive_failures"] = 0
                payload["pending_output"] = None
                payload["last_error"] = "stopped from dashboard"
                payload["pid"] = None
                _json_write(path, payload)
                stopped_modes.append(mode)

        if remaining_processes or remaining_jobs or remaining_state_pids:
            # Leave STOP in place if something survived; do not pretend the
            # stop was clean.
            result_ok = False
        else:
            result_ok = True
            try:
                STOP_FILE.unlink()
            except FileNotFoundError:
                pass
        warnings = []
        if process_error:
            warnings.append(f"process scan: {process_error}")
        if admin_error:
            warnings.append(f"admin bridge: {admin_error}")
        return {
            "ok": bool(result_ok),
            "stopped_modes": stopped_modes,
            "killed_pids": killed_pids,
            "killed_jobs": killed_jobs,
            "remaining_pids": [item["pid"] for item in remaining_processes],
            "remaining_state_pids": remaining_state_pids,
            "remaining_jobs": [job.get("id") for job in remaining_jobs],
            "warnings": warnings,
        }
