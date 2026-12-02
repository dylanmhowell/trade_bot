"""Launch the local API if needed, then start live mode with current defaults.

Scheduled for 7:15 local time (9:15 ET on this PC). Does nothing to wake
the machine — if it is off or asleep, the day's start is skipped.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "output" / "live" / "autostart.log"
SERVER_LOG = ROOT / "output" / "live" / "main.out.log"
HOST = "127.0.0.1"
PORT = 8000
PY = ROOT / "venv" / "Scripts" / "python.exe"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}\n"
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(line, end="")


def port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((HOST, PORT)) == 0


def start_server() -> None:
    python = str(PY if PY.exists() else Path(sys.executable))
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    out = open(SERVER_LOG, "a", encoding="utf-8")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        [python, str(ROOT / "main.py")],
        cwd=str(ROOT),
        stdout=out,
        stderr=subprocess.STDOUT,
        creationflags=flags,
        close_fds=False,
    )
    for _ in range(90):
        if port_open():
            return
        time.sleep(1)
    raise RuntimeError("main.py did not open port 8000 within 90s")


def start_live() -> None:
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/api/strategy/start",
        data=json.dumps({"mode": "live"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    log(f"start response {body}")
    payload = json.loads(body)
    if not payload.get("success"):
        raise RuntimeError(payload.get("error") or body)


def main() -> None:
    try:
        if port_open():
            log("API already listening")
        else:
            log("API down; launching main.py")
            start_server()
            log("API up")
        start_live()
        log("live mode started")
    except Exception as exc:
        log(f"FAILED {exc}")
        raise


if __name__ == "__main__":
    main()
