"""Build a clean source archive from this repository.

Local runtime data, credentials, the user's nameplate template and the
optional EasyMaple checkout are never included.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {
    ".git", ".venv", "dist", "__pycache__", ".pytest_cache",
    "bot/logs", "bot/captures", "third_party/easymaple",
    "bot/rl_data", "bot/rl_models",
}
EXCLUDED_ANYWHERE = {".git", ".venv", "dist", "__pycache__",
                     ".pytest_cache", ".idea", ".vscode"}
EXCLUDED_FILES = {
    ".DS_Store", "Thumbs.db", "bot/admin_token.txt",
    "bot/live_status.json", "bot/live_history.csv",
    "bot/STOP", "bot/FORCE_DRY", "bot/FORCE_BLUE_DRY",
    "bot/tuning.json", "bot/tuning.json.tmp",
    "bot/keybinds.json", "bot/keybinds.json.tmp",
    "bot/chat_settings.json", "bot/chat_settings.json.tmp",
    "bot/nameplate.png",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pem", ".key", ".env",
                     ".sqlite", ".sqlite3", ".db"}


def version() -> str:
    text = (ROOT / "bot" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not match:
        raise SystemExit("cannot find __version__ in bot/__init__.py")
    return match.group(1)


def excluded(rel: Path) -> bool:
    posix = rel.as_posix()
    if posix in EXCLUDED_FILES:
        return True
    if rel.name in EXCLUDED_FILES or rel.suffix in EXCLUDED_SUFFIXES:
        return True
    if any(part in EXCLUDED_ANYWHERE for part in rel.parts):
        return True
    return any(posix == d or posix.startswith(d + "/") for d in EXCLUDED_DIRS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", help="output zip path")
    args = ap.parse_args()
    ver = version()
    output = Path(args.output) if args.output else (
        ROOT / "dist" / f"MapleStoryAutoBot-v{ver}.zip"
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"MapleStoryAutoBot-v{ver}"
    count = 0
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if excluded(rel):
                continue
            archive.write(path, (Path(prefix) / rel).as_posix())
            count += 1
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    (output.with_suffix(output.suffix + ".sha256")).write_text(
        f"{digest}  {output.name}\n", encoding="ascii"
    )
    print(f"Wrote {output}")
    print(f"{count} files, {output.stat().st_size} bytes")
    print(f"SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
