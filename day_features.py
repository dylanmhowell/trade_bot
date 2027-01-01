"""Build one-row-per-RTH-day feature tables for idea screens.

Sources:
  - Session datasets under output/datasets/{tick_*,ohlcv1s_*}/ (manifest + .npz)
  - Long-history Databento-style 1s OHLC parquet (e.g. data/raw/NQ.parquet)

Features are path-independent (no strategy P&L). IB = first 60 minutes of RTH
(09:30–10:30 ET). Breaks are prints/bars after 10:30 that pierce IB high/low.

Example:
  python day_features.py --sessions output/datasets/tick_2026-06-15_to_2026-09-10
  python day_features.py --parquet data/raw/NQ.parquet --out output/day_features_nq.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional
from zoneinfo import ZoneInfo

import numpy as np

EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc

RTH_START_MIN = 9 * 60 + 30
IB_END_MIN = 10 * 60 + 30
RTH_END_MIN = 16 * 60

TICK_PTS = 0.25
ATR_LEN = 14

FEATURE_FIELDS = [
    "date",
    "dow",
    "source",
    "symbol",
    "n_prints",
    "rth_open_pts",
    "rth_high_pts",
    "rth_low_pts",
    "rth_close_pts",
    "day_range_pts",
    "ib_high_pts",
    "ib_low_pts",
    "ib_range_pts",
    "ib_break",  # none | high | low | both
    "ib_broke_high",
    "ib_broke_low",
    "atr_5m_mean_pts",
    "atr_5m_atr14_pts",
    "atr_15m_mean_pts",
    "atr_15m_atr14_pts",
]


def from_100ns(value: int) -> datetime:
    seconds, fraction = divmod(int(value), 10_000_000)
    return datetime.fromtimestamp(seconds, UTC).replace(microsecond=fraction // 10)


def ticks_to_pts(ticks: Optional[float]) -> Optional[float]:
    if ticks is None:
        return None
    return round(float(ticks) * TICK_PTS, 4)


def pts_to_ticks(pts: float) -> int:
    return int(round(float(pts) / TICK_PTS))


def _ib_break_label(broke_high: bool, broke_low: bool) -> str:
    if broke_high and broke_low:
        return "both"
    if broke_high:
        return "high"
    if broke_low:
        return "low"
    return "none"


def _wilder_atr_series(trs: list[float], length: int = ATR_LEN) -> list[float]:
    """Return per-bar Wilder ATR; 0.0 until `length` bars have closed."""
    out: list[float] = []
    atr: Optional[float] = None
    for i, tr in enumerate(trs):
        if i + 1 < length:
            out.append(0.0)
            continue
        if i + 1 == length:
            atr = sum(trs[:length]) / float(length)
        else:
            assert atr is not None
            atr = (atr * (length - 1) + tr) / float(length)
        out.append(float(atr))
    return out


def _bar_true_ranges(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> list[float]:
    trs: list[float] = []
    prev_close: Optional[float] = None
    for h, l, c in zip(highs.tolist(), lows.tolist(), closes.tolist()):
        hl = float(h - l)
        if prev_close is None:
            tr = hl
        else:
            tr = max(hl, abs(float(h) - prev_close), abs(float(l) - prev_close))
        trs.append(tr)
        prev_close = float(c)
    return trs


def _aggregate_ohlc_bars(
    minute_of_day: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    bar_minutes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Floor RTH minutes into bar_minutes buckets; return high/low/close arrays."""
    if minute_of_day.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty

    floored = (minute_of_day // bar_minutes) * bar_minutes
    h_arr = np.asarray(high, dtype=np.float64)
    l_arr = np.asarray(low, dtype=np.float64)
    c_arr = np.asarray(close, dtype=np.float64)

    changes = np.flatnonzero(floored[1:] != floored[:-1]) + 1
    starts = np.empty(changes.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes

    # Fast vectorized path when each bucket occurs in one contiguous run.
    if (
        floored.size == 1
        or bool(np.all(floored[1:] >= floored[:-1]))
        or np.unique(floored[starts]).size == starts.size
    ):
        ends = np.empty(starts.size, dtype=np.int64)
        ends[:-1] = starts[1:] - 1
        ends[-1] = floored.size - 1
        return (
            np.maximum.reduceat(h_arr, starts),
            np.minimum.reduceat(l_arr, starts),
            c_arr[ends].copy(),
        )

    # Non-monotonic fallback preserving first-seen bucket order.
    uniq, first_idx, inv = np.unique(floored, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    rank_of_uniq = np.empty_like(order)
    rank_of_uniq[order] = np.arange(uniq.size)
    group_ids = rank_of_uniq[inv]
    n_groups = uniq.size
    highs = np.full(n_groups, -np.inf, dtype=np.float64)
    lows = np.full(n_groups, np.inf, dtype=np.float64)
    closes = np.empty(n_groups, dtype=np.float64)
    np.maximum.at(highs, group_ids, h_arr)
    np.minimum.at(lows, group_ids, l_arr)
    closes[group_ids] = c_arr
    return highs, lows, closes


def _atr_feature_pair(
    minute_of_day: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    bar_minutes: int,
) -> tuple[Optional[float], Optional[float]]:
    """Return (mean TR in ticks, last Wilder ATR14 in ticks)."""
    if minute_of_day.size == 0:
        return None, None
    bh, bl, bc = _aggregate_ohlc_bars(minute_of_day, high, low, close, bar_minutes)
    if bh.size == 0:
        return None, None
    trs = _bar_true_ranges(bh, bl, bc)
    mean_tr = float(sum(trs) / len(trs)) if trs else None
    atr_series = _wilder_atr_series(trs)
    warm = [x for x in atr_series if x > 0]
    last_atr = warm[-1] if warm else None
    return mean_tr, last_atr


def features_from_rth_arrays(
    *,
    day: str,
    source: str,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    minute_of_day: np.ndarray,
    symbol: str = "",
) -> Optional[dict]:
    """Compute day features from RTH-only arrays (prices in quarter-ticks)."""
    n = int(close.size)
    if n == 0:
        return None

    ib_mask = (minute_of_day >= RTH_START_MIN) & (minute_of_day < IB_END_MIN)
    post_mask = (minute_of_day >= IB_END_MIN) & (minute_of_day < RTH_END_MIN)
    if not np.any(ib_mask):
        return None

    ib_high = float(np.max(high[ib_mask]))
    ib_low = float(np.min(low[ib_mask]))
    rth_high = float(np.max(high))
    rth_low = float(np.min(low))
    rth_open = float(close[0])
    rth_close = float(close[-1])

    broke_high = bool(np.any(high[post_mask] > ib_high)) if np.any(post_mask) else False
    broke_low = bool(np.any(low[post_mask] < ib_low)) if np.any(post_mask) else False

    atr5_mean, atr5_last = _atr_feature_pair(minute_of_day, high, low, close, 5)

    # atr_15m_mean: mean of warm Wilder samples (matches atr_daily / diag CSVs).
    bh15, bl15, bc15 = _aggregate_ohlc_bars(minute_of_day, high, low, close, 15)
    atr15_last: Optional[float] = None
    atr15_mean_warm: Optional[float] = None
    if bh15.size:
        trs15 = _bar_true_ranges(bh15, bl15, bc15)
        warm15 = [x for x in _wilder_atr_series(trs15) if x > 0]
        if warm15:
            atr15_last = warm15[-1]
            atr15_mean_warm = float(sum(warm15) / len(warm15))

    dow = date.fromisoformat(day).weekday()
    return {
        "date": day,
        "dow": dow,
        "source": source,
        "symbol": symbol or "",
        "n_prints": n,
        "rth_open_pts": ticks_to_pts(rth_open),
        "rth_high_pts": ticks_to_pts(rth_high),
        "rth_low_pts": ticks_to_pts(rth_low),
        "rth_close_pts": ticks_to_pts(rth_close),
        "day_range_pts": ticks_to_pts(rth_high - rth_low),
        "ib_high_pts": ticks_to_pts(ib_high),
        "ib_low_pts": ticks_to_pts(ib_low),
        "ib_range_pts": ticks_to_pts(ib_high - ib_low),
        "ib_break": _ib_break_label(broke_high, broke_low),
        "ib_broke_high": int(broke_high),
        "ib_broke_low": int(broke_low),
        "atr_5m_mean_pts": ticks_to_pts(atr5_mean),
        "atr_5m_atr14_pts": ticks_to_pts(atr5_last),
        "atr_15m_mean_pts": ticks_to_pts(atr15_mean_warm),
        "atr_15m_atr14_pts": ticks_to_pts(atr15_last),
    }


def _eastern_minute_and_day(ts_100ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized UTC 100ns → Eastern calendar day YYYYMMDD + minute-of-day."""
    if ts_100ns.size == 0:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty

    sec = (ts_100ns // 10_000_000).astype(np.int64)
    lo_s = int(sec[0])
    hi_s = int(sec[-1])
    if lo_s > hi_s:
        lo_s = int(np.min(sec))
        hi_s = int(np.max(sec))
    off0 = datetime.fromtimestamp(lo_s, UTC).astimezone(EASTERN).utcoffset()
    off1 = datetime.fromtimestamp(hi_s, UTC).astimezone(EASTERN).utcoffset()

    if off0 is not None and off0 == off1 and (hi_s - lo_s) < 30 * 86_400:
        local_sec = sec + int(off0.total_seconds())
        minutes = ((local_sec % 86_400) // 60).astype(np.int32)
        day_ord = local_sec // 86_400
        d_min = int(np.min(day_ord))
        d_max = int(np.max(day_ord))
        if d_min == d_max:
            dt_d = date.fromordinal(d_min + 719163)
            days = np.full(
                sec.size,
                dt_d.year * 10_000 + dt_d.month * 100 + dt_d.day,
                dtype=np.int32,
            )
        else:
            lut = np.empty(d_max - d_min + 1, dtype=np.int32)
            for k in range(lut.size):
                dt_d = date.fromordinal(d_min + k + 719163)
                lut[k] = dt_d.year * 10_000 + dt_d.month * 100 + dt_d.day
            days = lut[day_ord - d_min]
        return days, minutes

    import pandas as pd

    # 100ns → microseconds for pandas
    idx = pd.to_datetime(ts_100ns // 10, unit="us", utc=True).tz_convert(EASTERN)
    minutes = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int32)
    # YYYYMMDD int for grouping without object dates in the hot path
    days = (
        idx.year * 10_000 + idx.month * 100 + idx.day
    ).to_numpy(dtype=np.int32)
    return days, minutes


def _yyyymmdd_to_iso(value: int) -> str:
    y, rem = divmod(int(value), 10_000)
    m, d = divmod(rem, 100)
    return f"{y:04d}-{m:02d}-{d:02d}"


def load_session_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ts_100ns / last / volume from a session .npz or structured .npy."""
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        stamps = np.asarray(data["ts_100ns"], dtype=np.int64)
        last = np.asarray(data["last"], dtype=np.int32)
        volume = (
            np.asarray(data["volume"], dtype=np.int64)
            if "volume" in data.files
            else np.ones(len(last), dtype=np.int64)
        )
        data.close()
        return stamps, last, volume
    # structured .npy
    stamps = np.asarray(data["ts_100ns"], dtype=np.int64)
    last = np.asarray(data["last"], dtype=np.int32)
    volume = (
        np.asarray(data["volume"], dtype=np.int64)
        if "volume" in data.dtype.names
        else np.ones(len(last), dtype=np.int64)
    )
    return stamps, last, volume


def features_from_session_file(
    path: Path,
    *,
    day: Optional[str] = None,
    source: str = "session",
    symbol: str = "",
) -> Optional[dict]:
    stamps, last, _volume = load_session_npz(path)
    if last.size == 0:
        return None
    days, minutes = _eastern_minute_and_day(stamps)
    rth = (minutes >= RTH_START_MIN) & (minutes < RTH_END_MIN)
    if not np.any(rth):
        return None
    minutes = minutes[rth]
    last = last[rth].astype(np.float64)
    days = days[rth]
    # Prefer the Eastern date with the most RTH prints.
    uniq, counts = np.unique(days, return_counts=True)
    day_key = int(uniq[int(np.argmax(counts))])
    day_mask = days == day_key
    minutes = minutes[day_mask]
    last = last[day_mask]
    iso = day or _yyyymmdd_to_iso(day_key)
    # Session files store close-as-last (ticks); use last for H/L/C.
    return features_from_rth_arrays(
        day=iso,
        source=source,
        high=last,
        low=last,
        close=last,
        minute_of_day=minutes,
        symbol=symbol,
    )


def iter_manifest_sessions(sessions_dir: Path) -> Iterator[tuple[str, Path, str]]:
    """Yield (date, file_path, source_label) for a dataset folder."""
    manifest_path = sessions_dir / "manifest.json"
    source = sessions_dir.name
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest.get("sessions", []):
            day = row.get("date_eastern") or row.get("date")
            rel = row.get("file")
            if not day or not rel:
                continue
            if not row.get("include_in_primary", True):
                continue
            path = sessions_dir / rel
            if path.exists():
                yield str(day), path, source
        return
    # Fallback: glob day files
    for path in sorted(sessions_dir.glob("*.npz")) + sorted(sessions_dir.glob("*.npy")):
        stem = path.stem
        if len(stem) == 10 and stem[4] == "-" and stem[7] == "-":
            yield stem, path, source


def features_from_sessions_dir(
    sessions_dir: Path,
    *,
    limit: Optional[int] = None,
) -> list[dict]:
    rows: list[dict] = []
    for i, (day, path, source) in enumerate(iter_manifest_sessions(sessions_dir)):
        if limit is not None and i >= limit:
            break
        feat = features_from_session_file(path, day=day, source=source)
        if feat is not None:
            rows.append(feat)
    return rows


def _parquet_row_group_features(
    table,
    *,
    source: str,
) -> dict[tuple[int, str], dict]:
    """Accumulate per-(day, symbol) OHLC/minute arrays from one Arrow table."""
    import pandas as pd

    df = table.to_pandas()
    if df.empty:
        return {}
    ts = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(EASTERN)
    minutes = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=np.int32)
    rth = (minutes >= RTH_START_MIN) & (minutes < RTH_END_MIN)
    if not np.any(rth):
        return {}
    df = df.loc[rth].copy()
    minutes = minutes[rth]
    days = (
        ts[rth].dt.year * 10_000 + ts[rth].dt.month * 100 + ts[rth].dt.day
    ).to_numpy(dtype=np.int32)
    symbols = df["symbol"].astype(str).to_numpy()
    high = (df["high"].to_numpy(dtype=np.float64) / TICK_PTS)
    low = (df["low"].to_numpy(dtype=np.float64) / TICK_PTS)
    close = (df["close"].to_numpy(dtype=np.float64) / TICK_PTS)
    volume = df["volume"].to_numpy(dtype=np.int64)

    out: dict[tuple[int, str], dict] = {}
    for day_key in np.unique(days):
        dmask = days == day_key
        for sym in np.unique(symbols[dmask]):
            mask = dmask & (symbols == sym)
            key = (int(day_key), str(sym))
            bucket = out.setdefault(
                key,
                {
                    "high": [],
                    "low": [],
                    "close": [],
                    "minute": [],
                    "volume": 0,
                },
            )
            bucket["high"].append(high[mask])
            bucket["low"].append(low[mask])
            bucket["close"].append(close[mask])
            bucket["minute"].append(minutes[mask])
            bucket["volume"] += int(volume[mask].sum())
    return out


def _merge_parquet_buckets(
    dest: dict[tuple[int, str], dict],
    src: dict[tuple[int, str], dict],
) -> None:
    for key, bucket in src.items():
        cur = dest.setdefault(
            key,
            {"high": [], "low": [], "close": [], "minute": [], "volume": 0},
        )
        cur["high"].extend(bucket["high"])
        cur["low"].extend(bucket["low"])
        cur["close"].extend(bucket["close"])
        cur["minute"].extend(bucket["minute"])
        cur["volume"] += int(bucket["volume"])


def _parquet_rg_day_bounds(pf, rg_index: int) -> tuple[Optional[int], Optional[int]]:
    """Return (min_yyyymmdd_et, max_yyyymmdd_et) from row-group statistics."""
    import pandas as pd

    col = pf.metadata.row_group(rg_index).column(0)
    stats = col.statistics
    if stats is None or stats.min is None or stats.max is None:
        return None, None
    mn = pd.Timestamp(stats.min)
    mx = pd.Timestamp(stats.max)
    if mn.tzinfo is None or mx.tzinfo is None:
        # Row-group stats carry no timezone metadata; skip pruning rather than
        # assuming UTC (naive Eastern timestamps would shift day boundaries).
        return None, None
    mn_et = mn.tz_convert(EASTERN)
    mx_et = mx.tz_convert(EASTERN)
    lo = int(mn_et.year * 10_000 + mn_et.month * 100 + mn_et.day)
    hi = int(mx_et.year * 10_000 + mx_et.month * 100 + mx_et.day)
    return lo, hi


def features_from_parquet(
    path: Path,
    *,
    source: str = "parquet",
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit_days: Optional[int] = None,
) -> list[dict]:
    """Build day features from a 1s OHLC parquet (front-month by RTH volume)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    buckets: dict[tuple[int, str], dict] = {}
    start_i = int(start.replace("-", "")) if start else None
    end_i = int(end.replace("-", "")) if end else None

    for i in range(pf.num_row_groups):
        rg_lo, rg_hi = _parquet_rg_day_bounds(pf, i)
        if rg_lo is not None and end_i is not None and rg_lo > end_i:
            continue
        if rg_hi is not None and start_i is not None and rg_hi < start_i:
            continue
        # With a day limit and chronological row groups, stop once we already
        # have enough days and this group starts after the last kept day.
        if (
            limit_days is not None
            and start_i is None
            and end_i is None
            and rg_lo is not None
        ):
            seen_days = {k[0] for k in buckets}
            if len(seen_days) >= limit_days and rg_lo > max(seen_days):
                break

        table = pf.read_row_group(
            i,
            columns=["ts_event", "open", "high", "low", "close", "volume", "symbol"],
        )
        part = _parquet_row_group_features(table, source=source)
        if start_i is not None or end_i is not None:
            part = {
                k: v
                for k, v in part.items()
                if (start_i is None or k[0] >= start_i)
                and (end_i is None or k[0] <= end_i)
            }
        _merge_parquet_buckets(buckets, part)

    # Front month: for each day keep the symbol with the highest RTH volume.
    by_day: dict[int, tuple[str, dict]] = {}
    for (day_key, sym), bucket in buckets.items():
        prev = by_day.get(day_key)
        if prev is None or bucket["volume"] > prev[1]["volume"]:
            by_day[day_key] = (sym, bucket)

    rows: list[dict] = []
    for day_key in sorted(by_day):
        if limit_days is not None and len(rows) >= limit_days:
            break
        sym, bucket = by_day[day_key]
        high = np.concatenate(bucket["high"]) if bucket["high"] else np.zeros(0)
        low = np.concatenate(bucket["low"]) if bucket["low"] else np.zeros(0)
        close = np.concatenate(bucket["close"]) if bucket["close"] else np.zeros(0)
        minutes = (
            np.concatenate(bucket["minute"]) if bucket["minute"] else np.zeros(0, dtype=np.int32)
        )
        feat = features_from_rth_arrays(
            day=_yyyymmdd_to_iso(day_key),
            source=source,
            high=high,
            low=low,
            close=close,
            minute_of_day=minutes.astype(np.int32),
            symbol=sym,
        )
        if feat is not None:
            rows.append(feat)
    return rows


def write_csv(rows: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEATURE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in FEATURE_FIELDS})
    return len(rows)


def _dedupe_by_date(rows: list[dict], *, prefer: Optional[str] = None) -> list[dict]:
    """Keep one row per date; optional source name preference."""
    best: dict[str, dict] = {}
    for row in rows:
        day = row["date"]
        cur = best.get(day)
        if cur is None:
            best[day] = row
            continue
        if prefer and row.get("source") == prefer and cur.get("source") != prefer:
            best[day] = row
    return [best[d] for d in sorted(best)]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build per-RTH-day IB / ATR feature CSV for idea screens",
    )
    ap.add_argument(
        "--sessions",
        type=Path,
        nargs="*",
        default=[],
        help="one or more output/datasets/* session folders",
    )
    ap.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="1s OHLC parquet (e.g. data/raw/NQ.parquet)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("output/day_features.csv"),
        help="output CSV path",
    )
    ap.add_argument("--start", type=str, default=None, help="YYYY-MM-DD inclusive")
    ap.add_argument("--end", type=str, default=None, help="YYYY-MM-DD inclusive")
    ap.add_argument("--limit", type=int, default=None, help="max days per source")
    ap.add_argument(
        "--prefer",
        type=str,
        default=None,
        help="when dates collide across sources, prefer this source name substring",
    )
    args = ap.parse_args(argv)

    if not args.sessions and args.parquet is None:
        ap.error("provide --sessions and/or --parquet")

    rows: list[dict] = []
    for sessions_dir in args.sessions:
        if not sessions_dir.is_dir():
            raise SystemExit(f"sessions dir not found: {sessions_dir}")
        part = features_from_sessions_dir(sessions_dir, limit=args.limit)
        rows.extend(part)
        print(f"{sessions_dir}: {len(part)} days")

    if args.parquet is not None:
        if not args.parquet.is_file():
            raise SystemExit(f"parquet not found: {args.parquet}")
        part = features_from_parquet(
            args.parquet,
            source=args.parquet.name,
            start=args.start,
            end=args.end,
            limit_days=args.limit,
        )
        rows.extend(part)
        print(f"{args.parquet}: {len(part)} days")

    if args.start:
        rows = [r for r in rows if r["date"] >= args.start]
    if args.end:
        rows = [r for r in rows if r["date"] <= args.end]

    prefer = None
    if args.prefer:
        # Match full source or substring against collected source labels.
        prefer_matches = [r["source"] for r in rows if args.prefer in str(r["source"])]
        prefer = prefer_matches[0] if prefer_matches else args.prefer
    rows = _dedupe_by_date(rows, prefer=prefer)
    n = write_csv(rows, args.out)
    print(f"wrote {n} days → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
