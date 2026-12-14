"""Path-accurate Opening Range Breakout on 1s OHLC parquet.

IB = 09:30–10:30 ET. After 10:30, first break of IB high → long, IB low → short.
Stop at the opposite IB rail. Exit at RTH close (16:00) unless --target-r is set.

This is still 1s-bar research (Decision #2: not tick-proof). Use it to kill
theories before spending tick compute.

Example:
  python backtest_orb.py --parquet data/raw/NQ.parquet --out output/orb_bt
  python backtest_orb.py --parquet data/raw/NQ.parquet --target-r 1 --start 2022-01-01
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np

from day_features import (
    EASTERN,
    IB_END_MIN,
    RTH_END_MIN,
    RTH_START_MIN,
    TICK_PTS,
    _merge_parquet_buckets,
    _parquet_rg_day_bounds,
    _parquet_row_group_features,
    _yyyymmdd_to_iso,
    ticks_to_pts,
)


IS_END = "2022-01-01"


def simulate_day_orb(
    *,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    minute: np.ndarray,
    target_r: float = 0.0,
    min_ib_ticks: int = 20,
) -> Optional[dict]:
    """Return one trade dict or None if no IB / no break."""
    if high.size == 0:
        return None
    ib_mask = (minute >= RTH_START_MIN) & (minute < IB_END_MIN)
    post_mask = (minute >= IB_END_MIN) & (minute < RTH_END_MIN)
    if not np.any(ib_mask) or not np.any(post_mask):
        return None

    ib_high = float(np.max(high[ib_mask]))
    ib_low = float(np.min(low[ib_mask]))
    ib_range = ib_high - ib_low
    if ib_range < min_ib_ticks:
        return None

    post_idx = np.flatnonzero(post_mask)
    side = 0  # +1 long, -1 short
    entry = None
    stop = None
    target = None
    entry_i = None

    for i in post_idx:
        h = float(high[i])
        l = float(low[i])
        if side == 0:
            up = h > ib_high
            dn = l < ib_low
            if up and dn:
                # Same 1s bar pierces both — skip (ambiguous).
                return {
                    "side": "skip_both_same_bar",
                    "pnl_ticks": 0.0,
                    "ib_range_ticks": ib_range,
                    "exit": "skip",
                }
            if up:
                side = 1
                entry = ib_high
                stop = ib_low
                entry_i = int(i)
                if target_r > 0:
                    target = entry + target_r * ib_range
            elif dn:
                side = -1
                entry = ib_low
                stop = ib_high
                entry_i = int(i)
                if target_r > 0:
                    target = entry - target_r * ib_range
            continue

        # Manage open trade on this bar: stop first (conservative), then target.
        assert entry is not None and stop is not None
        if side == 1:
            if l <= stop:
                return _trade_result(
                    side="long",
                    entry=entry,
                    exit_px=stop,
                    ib_range=ib_range,
                    exit_reason="stop",
                    entry_i=entry_i,
                    exit_i=int(i),
                )
            if target is not None and h >= target:
                return _trade_result(
                    side="long",
                    entry=entry,
                    exit_px=target,
                    ib_range=ib_range,
                    exit_reason="target",
                    entry_i=entry_i,
                    exit_i=int(i),
                )
        else:
            if h >= stop:
                return _trade_result(
                    side="short",
                    entry=entry,
                    exit_px=stop,
                    ib_range=ib_range,
                    exit_reason="stop",
                    entry_i=entry_i,
                    exit_i=int(i),
                )
            if target is not None and l <= target:
                return _trade_result(
                    side="short",
                    entry=entry,
                    exit_px=target,
                    ib_range=ib_range,
                    exit_reason="target",
                    entry_i=entry_i,
                    exit_i=int(i),
                )

    if side == 0 or entry is None:
        return None

    # Session close on last post-IB close.
    last_i = int(post_idx[-1])
    exit_px = float(close[last_i])
    return _trade_result(
        side="long" if side == 1 else "short",
        entry=entry,
        exit_px=exit_px,
        ib_range=ib_range,
        exit_reason="close",
        entry_i=entry_i,
        exit_i=last_i,
    )


def _trade_result(
    *,
    side: str,
    entry: float,
    exit_px: float,
    ib_range: float,
    exit_reason: str,
    entry_i: Optional[int],
    exit_i: int,
) -> dict:
    signed = (exit_px - entry) if side == "long" else (entry - exit_px)
    return {
        "side": side,
        "entry_ticks": entry,
        "exit_ticks": exit_px,
        "pnl_ticks": signed,
        "ib_range_ticks": ib_range,
        "r_multiple": signed / ib_range if ib_range else None,
        "exit": exit_reason,
        "entry_i": entry_i,
        "exit_i": exit_i,
    }


def _finalize_buckets(
    buckets: dict[tuple[int, str], dict],
    *,
    until_day: Optional[int],
    target_r: float,
    min_ib_ticks: int,
) -> list[dict]:
    """Simulate front-month days with day_key < until_day (or all if until_day None)."""
    by_day: dict[int, tuple[str, dict]] = {}
    for (day_key, sym), bucket in list(buckets.items()):
        if until_day is not None and day_key >= until_day:
            continue
        prev = by_day.get(day_key)
        if prev is None or bucket["volume"] > prev[1]["volume"]:
            by_day[day_key] = (sym, bucket)

    trades: list[dict] = []
    for day_key in sorted(by_day):
        sym, bucket = by_day[day_key]
        high = np.concatenate(bucket["high"]) if bucket["high"] else np.zeros(0)
        low = np.concatenate(bucket["low"]) if bucket["low"] else np.zeros(0)
        close = np.concatenate(bucket["close"]) if bucket["close"] else np.zeros(0)
        minute = (
            np.concatenate(bucket["minute"]).astype(np.int32)
            if bucket["minute"]
            else np.zeros(0, dtype=np.int32)
        )
        # Stable chronological order within the day
        order = np.argsort(minute, kind="mergesort")
        high, low, close, minute = high[order], low[order], close[order], minute[order]
        result = simulate_day_orb(
            high=high,
            low=low,
            close=close,
            minute=minute,
            target_r=target_r,
            min_ib_ticks=min_ib_ticks,
        )
        # Drop finalized day keys from buckets
        for key in [k for k in buckets if k[0] == day_key]:
            del buckets[key]
        if result is None or result.get("side") == "skip_both_same_bar":
            continue
        day = _yyyymmdd_to_iso(day_key)
        trades.append(
            {
                "date": day,
                "split": "IS" if day < IS_END else "OOS",
                "symbol": sym,
                "side": result["side"],
                "exit": result["exit"],
                "ib_range_pts": ticks_to_pts(result["ib_range_ticks"]),
                "pnl_pts": ticks_to_pts(result["pnl_ticks"]),
                "r_multiple": result["r_multiple"],
                "entry_pts": ticks_to_pts(result["entry_ticks"]),
                "exit_pts": ticks_to_pts(result["exit_ticks"]),
            }
        )
    return trades


def run_orb_parquet(
    path: Path,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    target_r: float = 0.0,
    min_ib_pts: float = 5.0,
) -> list[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    buckets: dict[tuple[int, str], dict] = {}
    trades: list[dict] = []
    start_i = int(start.replace("-", "")) if start else None
    end_i = int(end.replace("-", "")) if end else None
    min_ib_ticks = int(round(min_ib_pts / TICK_PTS))

    for i in range(pf.num_row_groups):
        rg_lo, rg_hi = _parquet_rg_day_bounds(pf, i)
        if rg_lo is not None and end_i is not None and rg_lo > end_i:
            continue
        if rg_hi is not None and start_i is not None and rg_hi < start_i:
            continue

        table = pf.read_row_group(
            i,
            columns=["ts_event", "open", "high", "low", "close", "volume", "symbol"],
        )
        part = _parquet_row_group_features(table, source="parquet")
        if start_i is not None or end_i is not None:
            part = {
                k: v
                for k, v in part.items()
                if (start_i is None or k[0] >= start_i)
                and (end_i is None or k[0] <= end_i)
            }
        _merge_parquet_buckets(buckets, part)

        # Finalize days fully before this row group's earliest day.
        if rg_lo is not None:
            trades.extend(
                _finalize_buckets(
                    buckets,
                    until_day=rg_lo,
                    target_r=target_r,
                    min_ib_ticks=min_ib_ticks,
                )
            )

    trades.extend(
        _finalize_buckets(
            buckets,
            until_day=None,
            target_r=target_r,
            min_ib_ticks=min_ib_ticks,
        )
    )
    return trades


def _stats(pnls: list[float]) -> dict:
    if not pnls:
        return {"n": 0}
    a = np.asarray(pnls, dtype=np.float64)
    wins = a[a > 0]
    losses = a[a < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    pf = (
        gross_win / gross_loss
        if gross_loss > 0
        else (float("inf") if gross_win > 0 else None)
    )
    return {
        "n": int(len(a)),
        "win_rate": float((a > 0).mean()),
        "expectancy_pts": float(a.mean()),
        "sum_pts": float(a.sum()),
        "median_pts": float(np.median(a)),
        "p5_pts": float(np.quantile(a, 0.05)),
        "profit_factor": pf,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="1s path ORB backtest on NQ parquet")
    ap.add_argument("--parquet", type=Path, default=Path("data/raw/NQ.parquet"))
    ap.add_argument("--out", type=Path, default=Path("output/orb_bt"))
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--target-r", type=float, default=0.0, help="0 = hold to close")
    ap.add_argument("--min-ib", type=float, default=5.0)
    args = ap.parse_args(argv)

    print(
        f"ORB path backtest target_r={args.target_r} "
        f"start={args.start} end={args.end}",
        flush=True,
    )
    trades = run_orb_parquet(
        args.parquet,
        start=args.start,
        end=args.end,
        target_r=args.target_r,
        min_ib_pts=args.min_ib,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fields = [
        "date",
        "split",
        "symbol",
        "side",
        "exit",
        "ib_range_pts",
        "pnl_pts",
        "r_multiple",
        "entry_pts",
        "exit_pts",
    ]
    with (args.out / "trades.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in trades:
            w.writerow({k: row.get(k) for k in fields})

    summary = []
    for split in ("IS", "OOS", "ALL"):
        part = trades if split == "ALL" else [t for t in trades if t["split"] == split]
        s = _stats([float(t["pnl_pts"]) for t in part])
        r = _stats(
            [float(t["r_multiple"]) for t in part if t.get("r_multiple") is not None]
        )
        exits = {}
        for t in part:
            exits[t["exit"]] = exits.get(t["exit"], 0) + 1
        summary.append(
            {
                "split": split,
                **s,
                "expectancy_r": r.get("expectancy_pts"),
                "sum_r": r.get("sum_pts"),
                "exits": exits,
            }
        )

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    meta = {
        "parquet": str(args.parquet),
        "target_r": args.target_r,
        "min_ib_pts": args.min_ib,
        "start": args.start,
        "end": args.end,
        "caveat": "1s OHLC path; stop-before-target on same bar; not tick-proof",
        "n_trades": len(trades),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    for row in summary:
        print(
            f"{row['split']}: n={row.get('n')} wr={row.get('win_rate')} "
            f"exp_pts={row.get('expectancy_pts')} sum={row.get('sum_pts')} "
            f"exp_R={row.get('expectancy_r')} pf={row.get('profit_factor')} "
            f"exits={row.get('exits')}"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
