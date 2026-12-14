"""IB breakout sweep with ATR-scaled stops, R-multiple targets, and trails.

Entry (same as backtest_orb):
  IB = 09:30–10:30 ET. After 10:30, first break of IB high → long / IB low → short.
  Same 1s bar piercing both rails → skip.

Stops use **prior session** ATR from day_features (no same-day look-ahead):
  stop_dist = stop_mult × prior ATR (5m mean or 15m mean).

Exits (tested as separate variants):
  - hold to RTH close with ATR stop
  - take-profit at N × stop risk, else close
  - trailing stop: arm after +A R, trail B R behind favorable extreme

Sides: long-only, short-only, both.

Still 1s-bar research (Decision #2) — screen only, not tick-proof.

Example:
  python sweep_orb_atr.py --parquet data/raw/NQ.parquet \\
    --features output/day_features_nq.csv --out output/orb_atr_sweep
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from day_features import (
    IB_END_MIN,
    RTH_END_MIN,
    RTH_START_MIN,
    TICK_PTS,
    _parquet_rg_day_bounds,
    _yyyymmdd_to_iso,
    ticks_to_pts,
)


IS_END = "2022-01-01"
BAR_SECS = 15  # downsample post-entry path for sweep speed

STOP_MULTS = (0.5, 0.75, 1.0, 1.5, 2.0)
ATR_SOURCES = ("atr_5m_mean_pts", "atr_15m_mean_pts")
SIDES = ("long", "short", "both")
TP_RS = (1.0, 1.5, 2.0, 3.0)
# (activate_R, trail_offset_R)
TRAILS = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0))


@dataclass(frozen=True)
class Variant:
    atr_source: str
    stop_mult: float
    side: str
    exit_mode: str  # close | tp | trail
    tp_r: float = 0.0
    trail_activate_r: float = 0.0
    trail_offset_r: float = 0.0

    @property
    def name(self) -> str:
        base = f"{self.atr_source}|x{self.stop_mult}|{self.side}|{self.exit_mode}"
        if self.exit_mode == "tp":
            return f"{base}|tp{self.tp_r}"
        if self.exit_mode == "trail":
            return f"{base}|arm{self.trail_activate_r}|tr{self.trail_offset_r}"
        return base


def build_variants() -> list[Variant]:
    out: list[Variant] = []
    for atr_source, stop_mult, side in itertools.product(
        ATR_SOURCES, STOP_MULTS, SIDES
    ):
        out.append(
            Variant(atr_source, stop_mult, side, "close")
        )
        for tp_r in TP_RS:
            out.append(
                Variant(atr_source, stop_mult, side, "tp", tp_r=tp_r)
            )
        for arm, trail in TRAILS:
            out.append(
                Variant(
                    atr_source,
                    stop_mult,
                    side,
                    "trail",
                    trail_activate_r=arm,
                    trail_offset_r=trail,
                )
            )
    return out


def load_prior_atr(features_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(features_csv)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["prior_atr_5m_mean_pts"] = df["atr_5m_mean_pts"].shift(1)
    df["prior_atr_15m_mean_pts"] = df["atr_15m_mean_pts"].shift(1)
    return df


def _downsample_ohlc(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    sec: np.ndarray,
    bar_secs: int = BAR_SECS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if high.size == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    bucket = (sec // bar_secs) * bar_secs
    order: list[int] = []
    store: dict[int, list[float]] = {}
    for b, h, l, c in zip(bucket.tolist(), high.tolist(), low.tolist(), close.tolist()):
        b = int(b)
        if b not in store:
            store[b] = [float(h), float(l), float(c)]
            order.append(b)
        else:
            cur = store[b]
            if h > cur[0]:
                cur[0] = float(h)
            if l < cur[1]:
                cur[1] = float(l)
            cur[2] = float(c)
    bh = np.asarray([store[k][0] for k in order], dtype=np.float64)
    bl = np.asarray([store[k][1] for k in order], dtype=np.float64)
    bc = np.asarray([store[k][2] for k in order], dtype=np.float64)
    return bh, bl, bc


def extract_entry_event(
    *,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    minute: np.ndarray,
    sec: np.ndarray,
    min_ib_ticks: int,
) -> Optional[dict]:
    """Find first IB break and return side + downsampled post-entry path."""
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
    side = 0
    entry = None
    entry_pos = None
    for j, i in enumerate(post_idx):
        h = float(high[i])
        l = float(low[i])
        up = h > ib_high
        dn = l < ib_low
        if up and dn:
            return None  # ambiguous
        if up:
            side = 1
            entry = ib_high
            entry_pos = j
            break
        if dn:
            side = -1
            entry = ib_low
            entry_pos = j
            break
    if side == 0 or entry is None or entry_pos is None:
        return None

    # Path from entry bar through RTH end
    idx = post_idx[entry_pos:]
    ph, pl, pc = _downsample_ohlc(
        high[idx], low[idx], close[idx], sec[idx], BAR_SECS
    )
    return {
        "side": side,
        "entry_ticks": float(entry),
        "ib_range_ticks": float(ib_range),
        "high": ph,
        "low": pl,
        "close": pc,
    }


def simulate_trade(
    *,
    side: int,
    entry: float,
    stop_dist: float,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    exit_mode: str,
    tp_r: float,
    trail_activate_r: float,
    trail_offset_r: float,
) -> tuple[float, str]:
    """Return (pnl_ticks, exit_reason). Stop before target on the same bar."""
    if stop_dist <= 0 or high.size == 0:
        return 0.0, "invalid"

    if side == 1:
        stop = entry - stop_dist
        target = entry + tp_r * stop_dist if exit_mode == "tp" and tp_r > 0 else None
        peak = entry
        trail_armed = False
        for i in range(len(high)):
            h = float(high[i])
            l = float(low[i])
            if l <= stop:
                return stop - entry, "stop"
            if target is not None and h >= target:
                return target - entry, "target"
            if exit_mode == "trail":
                if h > peak:
                    peak = h
                fav_r = (peak - entry) / stop_dist
                if (not trail_armed) and fav_r >= trail_activate_r:
                    trail_armed = True
                if trail_armed:
                    trail_stop = peak - trail_offset_r * stop_dist
                    if trail_stop > stop:
                        stop = trail_stop
                    if l <= stop:
                        return stop - entry, "trail"
        return float(close[-1]) - entry, "close"

    # short
    stop = entry + stop_dist
    target = entry - tp_r * stop_dist if exit_mode == "tp" and tp_r > 0 else None
    trough = entry
    trail_armed = False
    for i in range(len(high)):
        h = float(high[i])
        l = float(low[i])
        if h >= stop:
            return entry - stop, "stop"
        if target is not None and l <= target:
            return entry - target, "target"
        if exit_mode == "trail":
            if l < trough:
                trough = l
            fav_r = (entry - trough) / stop_dist
            if (not trail_armed) and fav_r >= trail_activate_r:
                trail_armed = True
            if trail_armed:
                trail_stop = trough + trail_offset_r * stop_dist
                if trail_stop < stop:
                    stop = trail_stop
                if h >= stop:
                    return entry - stop, "trail"
    return entry - float(close[-1]), "close"


def _parquet_row_group_with_sec(table) -> dict[tuple[int, str], dict]:
    """Like day_features buckets, plus second-of-day for downsampling."""
    import pandas as pd

    df = table.to_pandas()
    if df.empty:
        return {}
    ts = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("America/New_York")
    minutes = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=np.int32)
    secs = (
        ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second
    ).to_numpy(dtype=np.int32)
    rth = (minutes >= RTH_START_MIN) & (minutes < RTH_END_MIN)
    if not np.any(rth):
        return {}
    df = df.loc[rth].copy()
    minutes = minutes[rth]
    secs = secs[rth]
    days = (
        ts[rth].dt.year * 10_000 + ts[rth].dt.month * 100 + ts[rth].dt.day
    ).to_numpy(dtype=np.int32)
    symbols = df["symbol"].astype(str).to_numpy()
    high = df["high"].to_numpy(dtype=np.float64) / TICK_PTS
    low = df["low"].to_numpy(dtype=np.float64) / TICK_PTS
    close = df["close"].to_numpy(dtype=np.float64) / TICK_PTS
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
                    "sec": [],
                    "volume": 0,
                },
            )
            bucket["high"].append(high[mask])
            bucket["low"].append(low[mask])
            bucket["close"].append(close[mask])
            bucket["minute"].append(minutes[mask])
            bucket["sec"].append(secs[mask])
            bucket["volume"] += int(volume[mask].sum())
    return out


def _merge_buckets(dest, src) -> None:
    for key, bucket in src.items():
        cur = dest.setdefault(
            key,
            {
                "high": [],
                "low": [],
                "close": [],
                "minute": [],
                "sec": [],
                "volume": 0,
            },
        )
        for field in ("high", "low", "close", "minute", "sec"):
            cur[field].extend(bucket[field])
        cur["volume"] += int(bucket["volume"])


def collect_events(
    parquet: Path,
    *,
    start: Optional[str],
    end: Optional[str],
    min_ib_pts: float,
) -> list[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet)
    buckets: dict[tuple[int, str], dict] = {}
    events: list[dict] = []
    start_i = int(start.replace("-", "")) if start else None
    end_i = int(end.replace("-", "")) if end else None
    min_ib_ticks = int(round(min_ib_pts / TICK_PTS))

    def finalize(until_day: Optional[int]) -> None:
        by_day: dict[int, tuple[str, dict]] = {}
        for (day_key, sym), bucket in list(buckets.items()):
            if until_day is not None and day_key >= until_day:
                continue
            prev = by_day.get(day_key)
            if prev is None or bucket["volume"] > prev[1]["volume"]:
                by_day[day_key] = (sym, bucket)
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
            sec = (
                np.concatenate(bucket["sec"]).astype(np.int32)
                if bucket["sec"]
                else np.zeros(0, dtype=np.int32)
            )
            order = np.argsort(sec, kind="mergesort")
            high, low, close, minute, sec = (
                high[order],
                low[order],
                close[order],
                minute[order],
                sec[order],
            )
            ev = extract_entry_event(
                high=high,
                low=low,
                close=close,
                minute=minute,
                sec=sec,
                min_ib_ticks=min_ib_ticks,
            )
            for key in [k for k in buckets if k[0] == day_key]:
                del buckets[key]
            if ev is None:
                continue
            day = _yyyymmdd_to_iso(day_key)
            events.append(
                {
                    "date": day,
                    "split": "IS" if day < IS_END else "OOS",
                    "symbol": sym,
                    **ev,
                }
            )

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
        part = _parquet_row_group_with_sec(table)
        if start_i is not None or end_i is not None:
            part = {
                k: v
                for k, v in part.items()
                if (start_i is None or k[0] >= start_i)
                and (end_i is None or k[0] <= end_i)
            }
        _merge_buckets(buckets, part)
        if rg_lo is not None:
            finalize(rg_lo)
        if (i + 1) % 100 == 0:
            print(f"  row_groups {i+1}/{pf.num_row_groups} events={len(events)}", flush=True)

    finalize(None)
    return events


def attach_prior_atr(events: list[dict], features: pd.DataFrame) -> list[dict]:
    feat = features.set_index(features["date"].dt.strftime("%Y-%m-%d"))
    out = []
    for ev in events:
        row = feat.loc[ev["date"]] if ev["date"] in feat.index else None
        if row is None:
            continue
        a5 = row["prior_atr_5m_mean_pts"]
        a15 = row["prior_atr_15m_mean_pts"]
        if pd.isna(a5) and pd.isna(a15):
            continue
        ev2 = dict(ev)
        ev2["prior_atr_5m_mean_pts"] = float(a5) if pd.notna(a5) else None
        ev2["prior_atr_15m_mean_pts"] = float(a15) if pd.notna(a15) else None
        out.append(ev2)
    return out


def _stats(pnls: list[float]) -> dict:
    if not pnls:
        return {
            "n": 0,
            "win_rate": None,
            "expectancy_pts": None,
            "sum_pts": None,
            "expectancy_r": None,
            "profit_factor": None,
            "p5_pts": None,
        }
    a = np.asarray(pnls, dtype=np.float64)
    wins = a[a > 0]
    losses = a[a < 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gw / gl if gl > 0 else (float("inf") if gw > 0 else None)
    return {
        "n": int(len(a)),
        "win_rate": float((a > 0).mean()),
        "expectancy_pts": float(a.mean()),
        "sum_pts": float(a.sum()),
        "p5_pts": float(np.quantile(a, 0.05)),
        "profit_factor": pf,
    }


def run_variant(events: list[dict], variant: Variant) -> dict:
    atr_key = (
        "prior_atr_5m_mean_pts"
        if variant.atr_source == "atr_5m_mean_pts"
        else "prior_atr_15m_mean_pts"
    )
    pnls_is: list[float] = []
    pnls_oos: list[float] = []
    rs_is: list[float] = []
    rs_oos: list[float] = []
    exits: dict[str, int] = {}

    for ev in events:
        side = int(ev["side"])
        if variant.side == "long" and side != 1:
            continue
        if variant.side == "short" and side != -1:
            continue
        atr_pts = ev.get(atr_key)
        if atr_pts is None or atr_pts <= 0:
            continue
        stop_dist = float(variant.stop_mult) * float(atr_pts) / TICK_PTS
        if stop_dist < 4:  # at least 1 point
            continue
        pnl_ticks, reason = simulate_trade(
            side=side,
            entry=float(ev["entry_ticks"]),
            stop_dist=stop_dist,
            high=ev["high"],
            low=ev["low"],
            close=ev["close"],
            exit_mode=variant.exit_mode,
            tp_r=float(variant.tp_r),
            trail_activate_r=float(variant.trail_activate_r),
            trail_offset_r=float(variant.trail_offset_r),
        )
        pnl_pts = ticks_to_pts(pnl_ticks)
        r_mult = float(pnl_ticks) / stop_dist if stop_dist else 0.0
        exits[reason] = exits.get(reason, 0) + 1
        if ev["split"] == "IS":
            pnls_is.append(pnl_pts)
            rs_is.append(r_mult)
        else:
            pnls_oos.append(pnl_pts)
            rs_oos.append(r_mult)

    def pack(split: str, pnls: list[float], rs: list[float]) -> dict:
        s = _stats(pnls)
        r = _stats(rs)
        return {
            "split": split,
            "n": s["n"],
            "win_rate": s["win_rate"],
            "expectancy_pts": s["expectancy_pts"],
            "sum_pts": s["sum_pts"],
            "p5_pts": s["p5_pts"],
            "profit_factor": s["profit_factor"],
            "expectancy_r": r["expectancy_pts"],
            "sum_r": r["sum_pts"],
        }

    all_pnls = pnls_is + pnls_oos
    all_rs = rs_is + rs_oos
    return {
        "variant": variant.name,
        "atr_source": variant.atr_source,
        "stop_mult": variant.stop_mult,
        "side": variant.side,
        "exit_mode": variant.exit_mode,
        "tp_r": variant.tp_r,
        "trail_activate_r": variant.trail_activate_r,
        "trail_offset_r": variant.trail_offset_r,
        "exits": exits,
        "IS": pack("IS", pnls_is, rs_is),
        "OOS": pack("OOS", pnls_oos, rs_oos),
        "ALL": pack("ALL", all_pnls, all_rs),
    }


def flatten_results(rows: list[dict]) -> list[dict]:
    flat = []
    for row in rows:
        for split in ("IS", "OOS", "ALL"):
            part = row[split]
            flat.append(
                {
                    "variant": row["variant"],
                    "atr_source": row["atr_source"],
                    "stop_mult": row["stop_mult"],
                    "side": row["side"],
                    "exit_mode": row["exit_mode"],
                    "tp_r": row["tp_r"],
                    "trail_activate_r": row["trail_activate_r"],
                    "trail_offset_r": row["trail_offset_r"],
                    "exits": json.dumps(row["exits"]),
                    **{f"{k}": part[k] for k in part if k != "split"},
                    "split": split,
                }
            )
    return flat


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ORB ATR stop / TP / trail sweep")
    ap.add_argument("--parquet", type=Path, default=Path("data/raw/NQ.parquet"))
    ap.add_argument(
        "--features", type=Path, default=Path("output/day_features_nq.csv")
    )
    ap.add_argument("--out", type=Path, default=Path("output/orb_atr_sweep"))
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--min-ib", type=float, default=5.0)
    ap.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="optional .npz cache path (default: <out>/events_cache.npz)",
    )
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="rebuild entry-event cache from parquet even if cache exists",
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cache_path = args.cache or (args.out / "events_cache.npz")

    if cache_path.exists() and not args.refresh:
        print(f"loading events from {cache_path}", flush=True)
        raw = np.load(cache_path, allow_pickle=True)
        events = list(raw["events"])
    else:
        print("collecting entry events from parquet…", flush=True)
        events = collect_events(
            args.parquet,
            start=args.start,
            end=args.end,
            min_ib_pts=args.min_ib,
        )
        np.savez_compressed(cache_path, events=np.array(events, dtype=object))
        print(f"cached {len(events)} events → {cache_path}", flush=True)

    features = load_prior_atr(args.features)
    events = attach_prior_atr(events, features)
    print(
        f"events with prior ATR: {len(events)} "
        f"(long={sum(1 for e in events if e['side']==1)}, "
        f"short={sum(1 for e in events if e['side']==-1)})",
        flush=True,
    )

    variants = build_variants()
    print(f"running {len(variants)} variants…", flush=True)
    results = []
    for i, variant in enumerate(variants, 1):
        results.append(run_variant(events, variant))
        if i % 50 == 0 or i == len(variants):
            print(f"  {i}/{len(variants)}", flush=True)

    flat = flatten_results(results)
    fields = list(flat[0].keys()) if flat else []
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)

    # Rank: require both IS and OOS n>=80 and positive expectancy_r
    by_name = {r["variant"]: r for r in results}
    ranked = []
    for r in results:
        is_ = r["IS"]
        oos = r["OOS"]
        if (is_["n"] or 0) < 80 or (oos["n"] or 0) < 80:
            continue
        if is_["expectancy_r"] is None or oos["expectancy_r"] is None:
            continue
        score = float(is_["expectancy_r"]) + float(oos["expectancy_r"])
        ranked.append(
            {
                "variant": r["variant"],
                "atr_source": r["atr_source"],
                "stop_mult": r["stop_mult"],
                "side": r["side"],
                "exit_mode": r["exit_mode"],
                "tp_r": r["tp_r"],
                "trail_activate_r": r["trail_activate_r"],
                "trail_offset_r": r["trail_offset_r"],
                "is_n": is_["n"],
                "is_wr": is_["win_rate"],
                "is_exp_r": is_["expectancy_r"],
                "is_exp_pts": is_["expectancy_pts"],
                "is_pf": is_["profit_factor"],
                "oos_n": oos["n"],
                "oos_wr": oos["win_rate"],
                "oos_exp_r": oos["expectancy_r"],
                "oos_exp_pts": oos["expectancy_pts"],
                "oos_pf": oos["profit_factor"],
                "score_is_oos_r": score,
                "both_positive_r": int(
                    is_["expectancy_r"] > 0 and oos["expectancy_r"] > 0
                ),
            }
        )
    ranked.sort(key=lambda x: (x["both_positive_r"], x["score_is_oos_r"]), reverse=True)
    with (args.out / "ranked.csv").open("w", newline="", encoding="utf-8") as f:
        if ranked:
            w = csv.DictWriter(f, fieldnames=list(ranked[0].keys()))
            w.writeheader()
            w.writerows(ranked)

    both = [r for r in ranked if r["both_positive_r"]]
    meta = {
        "parquet": str(args.parquet),
        "features": str(args.features),
        "n_events": len(events),
        "n_variants": len(variants),
        "bar_secs": BAR_SECS,
        "is_end": IS_END,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_ranked": len(ranked),
        "n_both_positive_r": len(both),
        "caveat": (
            "Prior-day ATR stops; 15s downsampled path; stop-before-target; "
            "1s research only — not tick-proof."
        ),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (args.out / "top_both_positive.json").write_text(
        json.dumps(both[:25], indent=2), encoding="utf-8"
    )

    print(json.dumps(meta, indent=2))
    print("\n=== Top variants with IS & OOS expectancy_r > 0 (n>=80 each) ===")
    if not both:
        print("(none)")
        print("\n=== Top by combined IS+OOS R anyway ===")
        show = ranked[:15]
    else:
        show = both[:15]
    for r in show:
        print(
            f"{r['variant']}\n"
            f"  IS  n={r['is_n']} wr={r['is_wr']:.3f} expR={r['is_exp_r']:.3f} "
            f"expPts={r['is_exp_pts']:.2f} pf={r['is_pf']}\n"
            f"  OOS n={r['oos_n']} wr={r['oos_wr']:.3f} expR={r['oos_exp_r']:.3f} "
            f"expPts={r['oos_exp_pts']:.2f} pf={r['oos_pf']}"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
