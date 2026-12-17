"""Small localhost-only privileged runner for the MapleStory controller.

The game process is elevated, so synthetic input only reaches it from a
same-or-higher integrity process.  This bridge lets the normal (medium
integrity) development shell start/cancel the bot scripts in an elevated
Python process without exposing a general shell.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8766
TOKEN_FILE = ROOT / "bot" / "admin_token.txt"
LOG_DIR = ROOT / "bot" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

if TOKEN_FILE.exists():
    TOKEN = TOKEN_FILE.read_text(encoding="utf-8").strip()
else:
    TOKEN = secrets.token_urlsafe(24)
    TOKEN_FILE.write_text(TOKEN, encoding="utf-8")

JOBS: dict[int, dict] = {}
NEXT_ID = [0]
LOCK = threading.Lock()
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def log(message: str) -> None:
    with (LOG_DIR / "admin_bridge.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def allowed_script(raw: str) -> Path:
    p = (ROOT / raw).resolve()
    try:
        rel = p.relative_to(ROOT)
    except ValueError:
        raise ValueError("script must stay inside the workspace")
    if p.suffix != ".py" or not p.is_file():
        raise ValueError("only Python scripts inside the workspace are allowed")
    # The elevated bridge is deliberately narrow: the distributed build only
    # needs to launch the bot itself.  Development/experimental scripts can be
    # enabled explicitly for a local bridge with MAPLE_BRIDGE_DEV=1, but this
    # must not be the default for a published copy.
    if rel.as_posix() == "bot/run_bot.py":
        return p
    if os.environ.get("MAPLE_BRIDGE_DEV") == "1" and rel.parts[0] in ("bot", "tests"):
        return p
    raise ValueError("this elevated bridge only launches bot/run_bot.py")


def start_job(script: str, args: list[str], name: str | None = None) -> dict:
    path = allowed_script(script)
    safe_args = [str(a) for a in args]
    with LOCK:
        NEXT_ID[0] += 1
        job_id = NEXT_ID[0]
    log_path = LOG_DIR / f"job_{job_id}_{path.stem}.log"
    log_fh = log_path.open("ab")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [str(PYTHON), "-u", str(path), *safe_args],
        cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    record = {"id": job_id, "pid": proc.pid, "script": script, "args": safe_args,
              "name": name or path.stem, "log": str(log_path), "proc": proc, "fh": log_fh,
              "started": time.time()}
    with LOCK:
        JOBS[job_id] = record
    log(f"start job {job_id} {script} {safe_args} pid={proc.pid}")
    return {"id": job_id, "pid": proc.pid, "log": str(log_path), "name": record["name"]}


def job_info(record: dict, tail: int = 0) -> dict:
    proc: subprocess.Popen = record["proc"]
    code = proc.poll()
    result = {"id": record["id"], "pid": record["pid"], "script": record["script"],
              "name": record["name"], "running": code is None, "exit_code": code,
              "log": record["log"], "started": record["started"]}
    if tail:
        try:
            lines = Path(record["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
            result["tail"] = "\n".join(lines[-tail:])
        except OSError:
            result["tail"] = ""
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "MapleAdminBridge/1"

    def log_message(self, fmt, *args):
        log(fmt % args)

    def _reply(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ping":
            # Readiness only.  Never disclose the bearer token here: any local
            # process can reach this endpoint.
            self._reply(200, {"ok": True, "pid": os.getpid()})
            return
        self._reply(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/rpc":
            self._reply(404, {"ok": False, "error": "not found"})
            return
        supplied = self.headers.get("X-Token") or ""
        if not secrets.compare_digest(supplied, TOKEN):
            self._reply(403, {"ok": False, "error": "bad token"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length) or b"{}")
            cmd = request.get("cmd")
            if cmd == "ping":
                self._reply(200, {"ok": True, "pid": os.getpid(), "cwd": str(ROOT)})
            elif cmd == "run":
                result = start_job(request["script"], request.get("args", []), request.get("name"))
                self._reply(200, {"ok": True, **result})
            elif cmd == "list":
                with LOCK:
                    jobs = [job_info(record, int(request.get("tail", 0))) for record in JOBS.values()]
                self._reply(200, {"ok": True, "jobs": jobs})
            elif cmd == "job":
                with LOCK:
                    record = JOBS.get(int(request["id"]))
                if not record:
                    self._reply(404, {"ok": False, "error": "no such job"})
                else:
                    self._reply(200, {"ok": True, **job_info(record, int(request.get("tail", 80)))})
            elif cmd == "kill":
                with LOCK:
                    record = JOBS.get(int(request["id"]))
                if not record:
                    self._reply(404, {"ok": False, "error": "no such job"})
                else:
                    proc: subprocess.Popen = record["proc"]
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    self._reply(200, {"ok": True, **job_info(record, 40)})
            elif cmd == "shutdown":
                self._reply(200, {"ok": True, "bye": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._reply(400, {"ok": False, "error": "unknown command"})
        except Exception as exc:  # keep the bridge alive on malformed requests
            log(f"rpc error: {exc!r}")
            self._reply(500, {"ok": False, "error": repr(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(f"bridge token file: {TOKEN_FILE}")
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"bridge listening on 127.0.0.1:{args.port} pid={os.getpid()}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
