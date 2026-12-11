"""Append-only live tick store for VA rebuild and later backtests.

Prints outside 09:30–16:00 ET are kept in the file. Value-area seeding
loads only the cash-session window.

Binary record layout (little-endian, 16 bytes):
  int64  ts_100ns
  int32  last       (price in ticks, same as session .npy)
  int32  volume

Files land at: output/live/ticks/{instrument}/{YYYY-MM-DD}.bin
"""

from __future__ import annotations

import argparse
import json
import struct
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np

EASTERN = ZoneInfo("America/New_York")
CME_DAILY_CLOSE = dtime(17, 0)
CME_DAILY_OPEN = dtime(18, 0)
RECORD_FMT = "<qii"
RECORD_SIZE = struct.calcsize(RECORD_FMT)
DEFAULT_ROOT = Path("output/live/ticks")


def is_futures_market_open(now: Optional[datetime] = None) -> bool:
    """True during CME Globex equity-index futures hours (ET).

    Schedule: Sun 18:00 ET → Fri 17:00 ET with a daily maintenance break
    17:00–18:00 ET Monday through Thursday; closed all day Saturday.
    """
    dt = (now if now is not None else datetime.now(EASTERN)).astimezone(EASTERN)
    wd = dt.weekday()  # Mon=0 .. Sun=6
    t = dt.time()
    if wd == 5:  # Saturday
        return False
    if wd == 6:  # Sunday
        return t >= CME_DAILY_OPEN
    if wd == 4:  # Friday
        return t < CME_DAILY_CLOSE
    # Monday–Thursday: closed only during 17:00–18:00 ET maintenance break
    return not (CME_DAILY_CLOSE <= t < CME_DAILY_OPEN)


def day_path(
    instrument: str,
    day: str,
    root: Path = DEFAULT_ROOT,
) -> Path:
    return root / instrument.lower() / f"{day}.bin"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


class LiveTickStore:
    """Crash-tolerant append log of live prints for one instrument."""

    def __init__(
        self,
        instrument: str,
        root: Path = DEFAULT_ROOT,
    ):
        self.instrument = instrument.lower()
        self.root = root
        self._fh = None
        self._day: Optional[str] = None
        self._path: Optional[Path] = None

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def _roll(self, day: str) -> None:
        if self._day == day and self._fh is not None:
            return
        self.close()
        self._day = day
        self._path = day_path(self.instrument, day, self.root)
        ensure_parent(self._path)
        self._fh = self._path.open("ab")

    def append(
        self,
        ts_100ns: int,
        price_ticks: int,
        volume: int,
        ts: Optional[datetime] = None,
    ) -> None:
        if volume <= 0:
            volume = 1
        if ts is None:
            # Derive Eastern day from 100ns stamp
            from backtest_va import from_100ns

            ts = from_100ns(int(ts_100ns)).astimezone(EASTERN)
        day = ts.astimezone(EASTERN).date().isoformat()
        self._roll(day)
        assert self._fh is not None
        self._fh.write(
            struct.pack(
                RECORD_FMT,
                int(ts_100ns),
                int(price_ticks),
                int(volume),
            )
        )

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()


def load_ticks(
    instrument: str,
    day: str,
    *,
    start_100ns: Optional[int] = None,
    end_100ns: Optional[int] = None,
    root: Path = DEFAULT_ROOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load stored ticks as (ts_100ns, last, volume) int arrays."""
    path = day_path(instrument, day, root)
    if not path.exists() or path.stat().st_size < RECORD_SIZE:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64),
        )

    raw = np.fromfile(path, dtype=np.dtype([
        ("ts", "<i8"),
        ("last", "<i4"),
        ("vol", "<i4"),
    ]))
    # Truncate partial trailing record if crash mid-write
    n = path.stat().st_size // RECORD_SIZE
    raw = raw[:n]
    if raw.size == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64),
        )

    ts = np.ascontiguousarray(raw["ts"], dtype=np.int64)
    last = np.ascontiguousarray(raw["last"], dtype=np.int32)
    vol = np.ascontiguousarray(raw["vol"], dtype=np.int64)

    if start_100ns is not None or end_100ns is not None:
        mask = np.ones(len(ts), dtype=bool)
        if start_100ns is not None:
            mask &= ts >= int(start_100ns)
        if end_100ns is not None:
            mask &= ts < int(end_100ns)
        ts, last, vol = ts[mask], last[mask], vol[mask]

    return ts, last, vol


def tick_coverage(
    instrument: str,
    day: str,
    root: Path = DEFAULT_ROOT,
) -> dict:
    ts, _, _ = load_ticks(instrument, day, root=root)
    if len(ts) == 0:
        return {"exists": False, "n": 0, "first_100ns": None, "last_100ns": None}
    return {
        "exists": True,
        "n": int(len(ts)),
        "first_100ns": int(ts[0]),
        "last_100ns": int(ts[-1]),
        "path": str(day_path(instrument, day, root)),
    }


def export_session_npy(
    instrument: str,
    day: str,
    out_path: Path,
    root: Path = DEFAULT_ROOT,
) -> dict:
    """Write a session-compatible .npy dict for backtests."""
    ts, last, vol = load_ticks(instrument, day, root=root)
    if len(ts) == 0:
        raise FileNotFoundError(f"no stored ticks for {instrument} {day}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path if out_path.suffix == ".npz" else out_path.with_suffix(".npz"),
        ts_100ns=ts,
        last=last,
        volume=vol,
    )
    meta = {
        "instrument": instrument.lower(),
        "date_eastern": day,
        "n": int(len(ts)),
        "source": "live_tick_store",
        "file": str(out_path),
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Live tick store utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show coverage for a day")
    p_info.add_argument("--instrument", default="mnq")
    p_info.add_argument("--day", required=True)

    p_exp = sub.add_parser("export", help="Export day to session .npz")
    p_exp.add_argument("--instrument", default="mnq")
    p_exp.add_argument("--day", required=True)
    p_exp.add_argument(
        "--out",
        type=Path,
        help="Output .npz path (default: output/datasets/live_ticks_{inst}/{day}.npz)",
    )

    args = ap.parse_args(argv)
    if args.cmd == "info":
        print(json.dumps(tick_coverage(args.instrument, args.day), indent=2))
        return 0
    if args.cmd == "export":
        out = args.out or Path(
            f"output/datasets/live_ticks_{args.instrument.lower()}/{args.day}.npz"
        )
        meta = export_session_npy(args.instrument, args.day, out)
        print(json.dumps(meta, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
