"""Command-line client for the elevated admin bridge (localhost only)."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN = (ROOT / "bot" / "admin_token.txt").read_text(encoding="utf-8").strip()
URL = "http://127.0.0.1:8766"


def call(cmd: str, **payload):
    body = json.dumps({"cmd": cmd, **payload}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        URL + "/rpc", data=body, method="POST",
        headers={"Content-Type": "application/json", "X-Token": TOKEN},
    )
    try:
        with urllib.request.urlopen(req, timeout=150) as res:
            return json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="op", required=True)
    sub.add_parser("ping")
    r = sub.add_parser("run")
    r.add_argument("script")
    r.add_argument("args", nargs=argparse.REMAINDER)
    r.add_argument("--name")
    j = sub.add_parser("job")
    j.add_argument("id", type=int)
    j.add_argument("--tail", type=int, default=80)
    j.add_argument("--wait", type=float, default=0)
    l = sub.add_parser("list")
    l.add_argument("--tail", type=int, default=0)
    k = sub.add_parser("kill")
    k.add_argument("id", type=int)
    sub.add_parser("shutdown")
    args = ap.parse_args()
    if args.op == "ping":
        try:
            with urllib.request.urlopen(URL + "/ping", timeout=3) as res:
                res.read()
            print(json.dumps(call("ping"), ensure_ascii=False))
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
        return
    if args.op == "run":
        print(json.dumps(call("run", script=args.script, args=args.args, name=args.name), ensure_ascii=False))
    elif args.op == "job":
        if args.wait:
            import time
            end = time.time() + args.wait
            while time.time() < end:
                info = call("job", id=args.id, tail=0)
                if not info.get("running"):
                    break
                time.sleep(0.25)
        print(json.dumps(call("job", id=args.id, tail=args.tail), ensure_ascii=False, indent=2))
    elif args.op == "list":
        print(json.dumps(call("list", tail=args.tail), ensure_ascii=False, indent=2))
    elif args.op == "kill":
        print(json.dumps(call("kill", id=args.id), ensure_ascii=False, indent=2))
    elif args.op == "shutdown":
        print(json.dumps(call("shutdown"), ensure_ascii=False))


if __name__ == "__main__":
    main()
