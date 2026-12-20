"""Local debug dashboard for RL training and live rollouts.

Run from the repository root:

    python scripts/rl_dashboard.py --open

The page polls ``/api/status`` once per second.  It also exposes a local
training-control panel (enabled by default, disable with ``--no-control``)
for starting/resuming/stopping the RL flywheel.  The control endpoints are
same-origin/POST-only behind a custom header; the server still never touches
the game client itself.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import webbrowser
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot.rl.config import DEFAULT_RL_CONFIG
from bot import rl_control
from bot.rl.history import history_tier
from bot.rl.rewards import (MODE_LABELS, MODE_NAMES, MODE_WEIGHTS,
                            REWARD_FORMULA, REWARD_TERM_LABELS,
                            REWARD_TERM_NOTES, REWARD_TERM_ORDER)

_CADENCE_CACHE: tuple[float, dict | None] | None = None


def _read_json(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8")
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _status_age(payload: dict) -> float | None:
    raw = payload.get("updated_at")
    if not raw:
        return None
    try:
        stamp = datetime.fromisoformat(str(raw))
        return max(0.0, time.time() - stamp.timestamp())
    except ValueError:
        return None


def _decorate_status(payload: dict | None, source: str,
                     path: Path) -> dict | None:
    if payload is None:
        return None
    status = dict(payload)
    base = path.resolve().parent
    frames = []
    for item in payload.get("frames", []) or []:
        if not isinstance(item, dict):
            continue
        relative = str(item.get("path", ""))
        if not relative:
            continue
        candidate = (base / relative).resolve()
        try:
            candidate.relative_to(base)
            available = candidate.is_file()
        except ValueError:
            available = False
        frame = dict(item)
        frame["url"] = "/frame/%s/%s" % (source, quote(relative, safe="/"))
        frame["available"] = available
        frames.append(frame)
    status["frames"] = frames
    status["_source"] = source
    status["_status_path"] = str(path)
    try:
        status["_age_seconds"] = max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        status["_age_seconds"] = _status_age(payload)
    status["_stale"] = bool(
        status.get("status") == "running"
        and (status.get("_age_seconds") or 0.0) > 120.0)
    return status


def _reward_payload() -> dict:
    return {
        "formula": REWARD_FORMULA,
        "terms": [
            {
                "key": key,
                "label": REWARD_TERM_LABELS.get(key, key),
                "note": REWARD_TERM_NOTES.get(key, ""),
            }
            for key in REWARD_TERM_ORDER
        ],
        "modes": [
            {
                "name": mode,
                "label": MODE_LABELS.get(mode, mode),
                "weights": asdict(MODE_WEIGHTS[mode]),
            }
            for mode in MODE_NAMES
        ],
    }


def _defaults_payload() -> dict:
    cfg = DEFAULT_RL_CONFIG
    return {
        "crop_width": int(cfg.crop_width),
        "crop_height": int(cfg.crop_height),
        "player_y_offset": int(cfg.player_y_offset),
        "input_width": int(cfg.input_width),
        "input_height": int(cfg.input_height),
        "action_interval": float(cfg.action_interval),
        "history_interval_target_seconds": float(cfg.history_interval),
        "history_sampling": "decision",
        "history_frames": 1,
        "history_tier": history_tier(1),
        "tier_labels": {
            "single": "单帧（低阶）",
            "motion": "运动历史（高阶）",
        },
    }


def _latest_observed_cadence(ttl: float = 15.0) -> dict | None:
    """Latest measured rollout cadence, used as a calibration display."""
    global _CADENCE_CACHE
    now = time.time()
    if _CADENCE_CACHE is not None and now - _CADENCE_CACHE[0] < ttl:
        return _CADENCE_CACHE[1]
    paths = sorted(
        ROOT.glob("bot/rl_data/datasets/rollouts/**/summary_*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    result: dict | None = None
    for path in paths[:40]:
        payload = _read_json(path)
        if not payload:
            continue
        try:
            transitions = int(payload.get("transitions", 0))
            wall = float(payload.get("rates", {}).get("wall_seconds", 0.0))
        except (TypeError, ValueError):
            continue
        if transitions < 50 or wall <= 0:
            continue
        result = {
            "seconds": wall / transitions,
            "transitions": transitions,
            "wall_seconds": wall,
            "source": str(path.relative_to(ROOT)).replace("\\", "/"),
            "ended_at": payload.get("ended_at"),
        }
        break
    _CADENCE_CACHE = (now, result)
    return result


def _flywheel_status(directory: Path) -> dict | None:
    candidates = []
    explicit = directory / "flywheel_status.json"
    if explicit.is_file():
        candidates.append(explicit)
    candidates.extend(directory.glob("flywheel*_state.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return _read_json(candidates[0])


def build_snapshot(training_path: Path, rollout_path: Path,
                   flywheel_path: Path | None = None, *,
                   runtime_dir: Path | None = None,
                   models_dir: Path | None = None,
                   control_enabled: bool = False) -> dict:
    training = _decorate_status(
        _read_json(training_path), "training", training_path)
    rollout = _decorate_status(
        _read_json(rollout_path), "rollout", rollout_path)
    candidates = [
        (item.get("_age_seconds") or 0.0, name, item)
        for name, item in (("training", training), ("rollout", rollout))
        if item is not None
    ]
    runtime = (Path(runtime_dir) if runtime_dir is not None
               else training_path.resolve().parent)
    summaries = rl_control.flywheel_summaries(runtime)
    active_mode = next((item["mode"] for item in summaries
                        if item.get("active")), None)
    if flywheel_path is None:
        if active_mode:
            flywheel = _read_json(rl_control.state_path(active_mode, runtime))
        else:
            flywheel = _flywheel_status(runtime)
    else:
        flywheel = _read_json(flywheel_path)
    running = [item for item in candidates
               if item[2].get("status") == "running"]
    pool = running or candidates
    current = min(pool, key=lambda item: item[0])[1] if pool else None
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "current": current,
        "training": training,
        "rollout": rollout,
        "flywheel": flywheel,
        "flywheels": summaries,
        "policies": rl_control.policy_catalog(models_dir),
        "control": {
            "enabled": bool(control_enabled),
            "runtime_dir": str(runtime),
            "active_mode": active_mode,
            "stop_file": str(rl_control.STOP_FILE),
        },
        "observed_cadence": _latest_observed_cadence(),
        "rewards": _reward_payload(),
        "defaults": _defaults_payload(),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "MapleStoryAutoBot-RLDashboard/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter terminal
        print("[dashboard] " + fmt % args, file=sys.stderr)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/status":
            self._json(build_snapshot(
                self.server.training_path, self.server.rollout_path,
                runtime_dir=self.server.runtime_dir,
                models_dir=self.server.models_dir,
                control_enabled=self.server.control_enabled))
            return
        if path == "/":
            try:
                html = (ROOT / "bot" / "rl" / "dashboard.html").read_bytes()
            except OSError as exc:
                self._send(500, ("dashboard.html missing: %s" % exc).encode(),
                           "text/plain; charset=utf-8")
                return
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path.startswith("/frame/"):
            self._serve_frame(path)
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def _control_allowed(self) -> bool:
        if not self.server.control_enabled:
            self._json({"ok": False, "error": "dashboard controls are disabled"},
                       403)
            return False
        # Requiring a non-simple header blocks cross-site form POSTs without
        # needing cookies or a separate account system.
        if self.headers.get("X-Dashboard-Control") != "1":
            self._json({"ok": False,
                        "error": "missing X-Dashboard-Control header"}, 403)
            return False
        return True

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path not in ("/api/flywheel/start", "/api/flywheel/stop"):
            self._json({"ok": False, "error": "not found"}, 404)
            return
        if not self._control_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > 64 * 1024:
            self._json({"ok": False, "error": "request too large"}, 413)
            return
        raw = self.rfile.read(max(0, length)) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
        except (UnicodeDecodeError, ValueError) as exc:
            self._json({"ok": False, "error": f"invalid JSON: {exc}"}, 400)
            return
        try:
            if path == "/api/flywheel/start":
                result = rl_control.start_flywheel(
                    mode=str(payload.get("mode") or ""),
                    fresh=bool(payload.get("fresh")),
                    policy=payload.get("policy"),
                    cycles=payload.get("cycles", 0),
                    runtime_dir=self.server.runtime_dir,
                    models_dir=self.server.models_dir,
                    logs_dir=self.server.logs_dir,
                )
                self.log_message("start flywheel %s pid=%s", result.get("mode"),
                                 result.get("pid"))
            else:
                result = rl_control.stop_flywheels(
                    runtime_dir=self.server.runtime_dir,
                    logs_dir=self.server.logs_dir)
                self.log_message("stop flywheel result=%s", result)
                if not result.get("ok"):
                    self._json(result, 500)
                    return
            self._json(result)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except RuntimeError as exc:
            self._json({"ok": False, "error": str(exc)}, 409)
        except Exception as exc:
            self._json({"ok": False,
                        "error": f"{type(exc).__name__}: {exc}"}, 500)

    def _serve_frame(self, path: str) -> None:
        parts = path.split("/", 3)
        if len(parts) != 4:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        _empty, _frame, source, relative = parts
        if source == "training":
            base = self.server.training_path.resolve().parent
        elif source == "rollout":
            base = self.server.rollout_path.resolve().parent
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        candidate = (base / relative).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            self._send(403, b"forbidden", "text/plain; charset=utf-8")
            return
        if not candidate.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        content_type = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        try:
            body = candidate.read_bytes()
        except OSError:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        self._send(200, body, content_type)


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], training_path: Path,
                 rollout_path: Path, *, runtime_dir: Path | None = None,
                 models_dir: Path | None = None, logs_dir: Path | None = None,
                 control_enabled: bool = True):
        self.training_path = training_path
        self.rollout_path = rollout_path
        self.runtime_dir = (Path(runtime_dir) if runtime_dir is not None
                            else training_path.resolve().parent)
        self.models_dir = (Path(models_dir) if models_dir is not None
                           else ROOT / "bot" / "rl_models" / "models")
        self.logs_dir = (Path(logs_dir) if logs_dir is not None
                         else ROOT / "bot" / "logs")
        self.control_enabled = bool(control_enabled)
        super().__init__(address, DashboardHandler)


def parse_args() -> argparse.Namespace:
    runtime = ROOT / "bot" / "rl_models" / "runtime"
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime-dir", default=str(runtime),
                    help="directory with training/rollout status files")
    ap.add_argument("--training-status", default=None,
                    help="override training_status.json path")
    ap.add_argument("--rollout-status", default=None,
                    help="override rollout_status.json path")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true",
                    help="open the dashboard in the default browser")
    ap.add_argument("--models-dir", default=str(
        ROOT / "bot" / "rl_models" / "models"))
    ap.add_argument("--logs-dir", default=str(ROOT / "bot" / "logs"))
    ap.add_argument("--no-control", action="store_true",
                    help="serve the read-only dashboard without start/stop APIs")
    ap.add_argument("--snapshot", action="store_true",
                    help="print one JSON snapshot and exit")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    runtime = Path(args.runtime_dir)
    training_path = (Path(args.training_status)
                     if args.training_status
                     else runtime / "training_status.json")
    rollout_path = (Path(args.rollout_status)
                    if args.rollout_status
                    else runtime / "rollout_status.json")
    if args.snapshot:
        print(json.dumps(build_snapshot(training_path, rollout_path),
                         ensure_ascii=False, indent=2))
        return 0
    server = DashboardServer(
        (args.bind, args.port), training_path, rollout_path,
        runtime_dir=runtime, models_dir=Path(args.models_dir),
        logs_dir=Path(args.logs_dir),
        control_enabled=not args.no_control)
    port = server.server_address[1]
    url = "http://%s:%d/" % (args.bind, port)
    print("RL debug dashboard: %s" % url)
    print("status files: %s ; %s" % (training_path, rollout_path))
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
