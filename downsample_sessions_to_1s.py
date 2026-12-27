"""Downsample tick/session npz|npy to 1-second last prints (OHLCV-like)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def downsample_arrays(ts: np.ndarray, last: np.ndarray, vol: np.ndarray):
    # Bucket by integer second (ts is 100ns).
    sec = ts // 10_000_000
    if len(sec) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )
    # Keep last print in each second; sum volume.
    order = np.argsort(sec, kind="mergesort")
    sec_s = sec[order]
    last_s = last[order]
    vol_s = vol[order].astype(np.int64)
    change = np.r_[True, sec_s[1:] != sec_s[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:] - 1, len(sec_s) - 1]
    out_ts = (sec_s[ends] * 10_000_000).astype(np.int64)
    out_last = last_s[ends].astype(np.int32)
    out_vol = np.add.reduceat(vol_s, starts).astype(np.int64)
    return out_ts, out_last, out_vol


def load_session(path: Path):
    data = np.load(path)
    if hasattr(data, "files"):
        return (
            np.asarray(data["ts_100ns"], dtype=np.int64),
            np.asarray(data["last"], dtype=np.int32),
            np.asarray(data["volume"], dtype=np.int64),
        )
    # structured npy
    return (
        np.asarray(data["ts_100ns"], dtype=np.int64),
        np.asarray(data["last"], dtype=np.int32),
        np.asarray(data["volume"], dtype=np.int64),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=Path, default=Path("output/datasets/tick_2026-06-15_to_2026-09-10"))
    ap.add_argument("--out", type=Path, default=Path("output/datasets/ohlcv1s_fromticks"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.sessions.resolve() == args.out.resolve():
        ap.error("--out must differ from --sessions")
    man = json.loads((args.sessions / "manifest.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    sel = [r for r in man["sessions"] if r.get("include_in_primary")]
    if args.limit:
        sel = sel[: args.limit]

    out_sessions = []
    for i, s in enumerate(sel, 1):
        src = args.sessions / s["file"]
        ts, last, vol = load_session(src)
        ots, olast, ovol = downsample_arrays(ts, last, vol)
        day = s["date_eastern"]
        out_name = f"{day}.npz"
        np.savez_compressed(args.out / out_name, ts_100ns=ots, last=olast, volume=ovol)
        out_sessions.append({
            "date_eastern": day,
            "file": out_name,
            "include_in_primary": True,
            "records": int(len(ots)),
            "note": "1s downsample from ticks (last print + sum volume)",
            "src_records": int(len(ts)),
        })
        print(
            f"[{i}/{len(sel)}] {day}  {len(ts):,} -> {len(ots):,} bars",
            flush=True,
        )

    (args.out / "manifest.json").write_text(
        json.dumps({**{k: v for k, v in man.items() if k not in ("summary", "sessions")}, "summary": {"sessions": len(out_sessions)}, "sessions": out_sessions}, indent=2),
        encoding="utf-8",
    )
    print(f"done: {len(out_sessions)} sessions -> {args.out}")


if __name__ == "__main__":
    main()
