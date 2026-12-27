"""CVD vs value-area trade outcomes (exploratory).

Reads NinjaTrader .Last.txt (bid;last;ask;volume), Lee-Ready CVD, runs a VA
variant, and scores CVD slope / swing divergence at entry across lookbacks
(including 5-minute).

Examples:
  .\\venv\\Scripts\\python.exe analyze_cvd_va.py `
    \"C:\\Users\\Dylan\\Downloads\\MES_*\\MES *.Last.txt\" `
    --instrument mes --out output/cvd_va_mes_full

  .\\venv\\Scripts\\python.exe analyze_cvd_va.py `
    path1.Last.txt path2.Last.txt --instrument mnq --out output/cvd_va_mnq
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, datetime, time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from numba import njit

from instruments import champion_params, get_instrument, price_window
from sweep import (
    COMMISSION_CENTS,
    EASTERN,
    NET_COL,
    _k60,
    build_profile,
    from_100ns,
    session_mean_atr_ticks,
    simulate,
    timestamp_100ns,
)

UTC = ZoneInfo("UTC")
CT = ZoneInfo("America/Chicago")
TICK_SIZE = 0.25
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ZONES = {
    "utc": UTC,
    "ct": CT,
    "et": EASTERN,
}
# Match convert_sessions.py RTH window (seconds from midnight Eastern).
RTH_START_SEC = 9 * 3600 + 30 * 60
RTH_END_SEC = 16 * 3600

# Lookbacks to score at each entry (secs). 5 min called out as historically useful.
SLOPE_WINDOWS = (60, 300, 900, 1800)       # 1m, 5m, 15m, 30m
SWING_WINDOWS = (300, 900, 1800)           # 5m, 15m, 30m


def to_100ns(dt: datetime) -> int:
    e = dt.astimezone(UTC) - EPOCH
    return (
        e.days * 86_400 * 10_000_000
        + e.seconds * 10_000_000
        + e.microseconds * 10
    )


def parse_nt_line(line: str, tz):
    parts = line.split(";")
    if len(parts) < 5:
        return None
    head = parts[0].split()
    if len(head) != 3:
        return None
    try:
        dt = datetime.strptime(head[0] + " " + head[1], "%Y%m%d %H%M%S")
    except ValueError:
        return None
    frac = head[2]
    micro = int(frac) // 10 if len(frac) == 7 else (
        int(frac) if len(frac) == 6 else 0
    )
    try:
        bid = float(parts[1])
        last = float(parts[2])
        ask = float(parts[3])
        vol = int(float(parts[4]))
    except (ValueError, IndexError):
        return None
    if vol <= 0 or last <= 0 or bid <= 0 or ask <= 0:
        return None
    return dt.replace(microsecond=micro, tzinfo=tz), bid, last, ask, vol


@njit(cache=True)
def lee_ready_cvd(last, bid, ask, vol):
    n = len(last)
    signed = np.empty(n, dtype=np.int64)
    prev = 1
    for i in range(n):
        px = last[i]
        b = bid[i]
        a = ask[i]
        if px >= a:
            s = 1
        elif px <= b:
            s = -1
        else:
            mid = (b + a) // 2
            if px > mid:
                s = 1
            elif px < mid:
                s = -1
            else:
                s = prev
        signed[i] = s * vol[i]
        prev = s
    cvd = np.empty(n, dtype=np.int64)
    acc = 0
    for i in range(n):
        acc += signed[i]
        cvd[i] = acc
    return signed, cvd


def load_raw_days(
    sources: list[Path],
    *,
    start: date | None,
    end: date | None,
    tz=UTC,
    rth_only: bool = True,
) -> dict[str, dict]:
    by_day: dict[str, dict] = defaultdict(
        lambda: {"ts": [], "last": [], "bid": [], "ask": [], "vol": []}
    )
    n = 0
    skipped = 0
    for src in sources:
        print(f"reading {src} (tz={tz.key}, rth_only={rth_only}) ...", flush=True)
        with src.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line[0].isalpha():
                    continue
                rec = parse_nt_line(line, tz)
                if rec is None:
                    skipped += 1
                    continue
                dt, bid, last, ask, vol = rec
                et = dt.astimezone(EASTERN)
                key = et.date()
                if start and key < start:
                    continue
                if end and key > end:
                    continue
                if rth_only:
                    sec = et.hour * 3600 + et.minute * 60 + et.second
                    if not (RTH_START_SEC <= sec < RTH_END_SEC):
                        continue
                bucket = by_day[key.isoformat()]
                bucket["ts"].append(to_100ns(dt))
                bucket["last"].append(int(round(last / TICK_SIZE)))
                bucket["bid"].append(int(round(bid / TICK_SIZE)))
                bucket["ask"].append(int(round(ask / TICK_SIZE)))
                bucket["vol"].append(vol)
                n += 1
                if n % 5_000_000 == 0:
                    print(f"  … {n:,} ticks kept", flush=True)
    print(
        f"kept {n:,} ticks across {len(by_day)} days (skipped {skipped})",
        flush=True,
    )
    out = {}
    for day, b in by_day.items():
        out[day] = {
            "ts": np.asarray(b["ts"], dtype=np.int64),
            "last": np.asarray(b["last"], dtype=np.int32),
            "bid": np.asarray(b["bid"], dtype=np.int32),
            "ask": np.asarray(b["ask"], dtype=np.int32),
            "vol": np.asarray(b["vol"], dtype=np.int64),
        }
    return out


def attach_cvd(day: dict) -> None:
    signed, cvd = lee_ready_cvd(day["last"], day["bid"], day["ask"], day["vol"])
    day["delta"] = signed
    day["cvd"] = cvd


@njit(cache=True)
def _window_start(ts, i, lookback_secs):
    if i <= 0:
        return 0
    target = ts[i] - lookback_secs * 10_000_000
    j = i
    while j > 0 and ts[j] > target:
        j -= 1
    return j


def cvd_slope(cvd: np.ndarray, ts: np.ndarray, i: int, lookback_secs: int) -> float:
    j = _window_start(ts, i, lookback_secs)
    return float(cvd[i] - cvd[j])


def swing_divergence(
    last: np.ndarray,
    cvd: np.ndarray,
    ts: np.ndarray,
    i: int,
    *,
    direction: int,
    swing_secs: int,
) -> int:
    """Half-window extremes: LL+CVD HL (long) / HH+CVD LH (short)."""
    if i <= 1:
        return 0
    j0 = _window_start(ts, i, swing_secs)
    window_px = last[j0 : i + 1]
    window_cvd = cvd[j0 : i + 1]
    if len(window_px) < 20:
        return 0
    mid = len(window_px) // 2
    if direction > 0:
        early_lo_i = int(np.argmin(window_px[:mid]))
        late_lo_i = mid + int(np.argmin(window_px[mid:]))
        px_ll = window_px[late_lo_i] <= window_px[early_lo_i]
        cvd_hl = window_cvd[late_lo_i] > window_cvd[early_lo_i]
        if px_ll and cvd_hl:
            return 1
        if px_ll and not cvd_hl:
            return -1
        return 0
    early_hi_i = int(np.argmax(window_px[:mid]))
    late_hi_i = mid + int(np.argmax(window_px[mid:]))
    px_hh = window_px[late_hi_i] >= window_px[early_hi_i]
    cvd_lh = window_cvd[late_hi_i] < window_cvd[early_hi_i]
    if px_hh and cvd_lh:
        return 1
    if px_hh and not cvd_lh:
        return -1
    return 0


def find_entry_index(ts: np.ndarray, entry_stamp: int) -> int:
    i = int(np.searchsorted(ts, entry_stamp, side="left"))
    if i >= len(ts):
        return len(ts) - 1
    return i


def summarize(rows: list[dict], label: str) -> dict:
    if not rows:
        return {"label": label, "n": 0, "net": 0.0, "win_rate": 0.0, "expectancy": 0.0}
    nets = np.array([r["net"] for r in rows], dtype=float)
    return {
        "label": label,
        "n": len(rows),
        "net": float(nets.sum()) / 100.0,
        "win_rate": float((nets > 0).mean()),
        "expectancy": float(nets.mean()) / 100.0,
    }


def print_summary(s: dict) -> None:
    if s["n"] == 0:
        print(f"  {s['label']:<36} n=0")
        return
    print(
        f"  {s['label']:<36} n={s['n']:<4} "
        f"net=${s['net']:>9.2f}  wr={s['win_rate']:.1%}  "
        f"E=${s['expectancy']:>7.2f}"
    )


def build_variant(instrument: str, champ: dict):
    if instrument == "mes":
        return _k60(
            name="MES_stop5pt_push0_ATR5_be_nofri",
            stop_ticks=20,
            lots=2,
            tp1_lots=1,
            tp1_ticks=champ["tp1_ticks"],
            min_poc_dist=champ["min_poc_dist"],
            move_be=True,
            opp_pull_ticks=0,
            no_friday=True,
            atr_mult=champ["atr_mult"],
            atr_lookback_days=champ["atr_lookback_days"],
            tp1_max_ticks=champ["tp1_max_ticks"],
        )
    # MNQ live-style champion with push25
    return _k60(
        name="MNQ_ATR5_be_push25_nofri",
        stop_ticks=champ["stop_ticks"],
        lots=2,
        tp1_lots=1,
        tp1_ticks=champ["tp1_ticks"],
        min_poc_dist=champ["min_poc_dist"],
        move_be=True,
        opp_pull_ticks=champ["opp_pull_ticks"],
        no_friday=True,
        atr_mult=champ["atr_mult"],
        atr_lookback_days=champ["atr_lookback_days"],
        tp1_max_ticks=champ["tp1_max_ticks"],
    )


def score_filters(trade_rows: list[dict], slope_key: str, div_key: str) -> list[dict]:
    buckets = [
        summarize(trade_rows, "all"),
        summarize(
            [r for r in trade_rows if r[slope_key]], f"{slope_key} aligned"
        ),
        summarize(
            [r for r in trade_rows if not r[slope_key]], f"{slope_key} opposed"
        ),
        summarize(
            [r for r in trade_rows if r[div_key] == 1], f"{div_key} +"
        ),
        summarize(
            [r for r in trade_rows if r[div_key] == -1], f"{div_key} -"
        ),
        summarize(
            [r for r in trade_rows if r[slope_key] or r[div_key] == 1],
            f"filter: {slope_key}+ OR {div_key}+",
        ),
        summarize(
            [r for r in trade_rows if r[slope_key] and r[div_key] != -1],
            f"filter: {slope_key}+ & not {div_key}-",
        ),
        summarize(
            [r for r in trade_rows if r[slope_key] and r[div_key] == 1],
            f"filter: {slope_key}+ AND {div_key}+",
        ),
    ]
    return buckets


def main():
    ap = argparse.ArgumentParser(description="CVD divergence vs VA trades")
    ap.add_argument(
        "src", type=Path, nargs="+",
        help="one or more NinjaTrader .Last.txt exports",
    )
    ap.add_argument("--instrument", choices=("mnq", "mes"), default="mes")
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument(
        "--tz", choices=tuple(ZONES), default="utc",
        help="timestamp zone of the NT export (Jun-Sep MNQ was ingested as utc)",
    )
    ap.add_argument(
        "--all-hours", action="store_true",
        help="keep non-RTH ticks (default: RTH only, matching tick datasets)",
    )
    ap.add_argument("--out", type=Path, default=Path("output/cvd_va_study"))
    args = ap.parse_args()

    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None
    missing = [p for p in args.src if not p.exists()]
    if missing:
        raise SystemExit(f"missing sources: {missing}")

    days = load_raw_days(
        args.src,
        start=start,
        end=end,
        tz=ZONES[args.tz],
        rth_only=not args.all_hours,
    )
    if not days:
        raise SystemExit("no days in range")

    champ = champion_params(args.instrument)
    tick_cents = int(champ["tick_cents"])
    variant = build_variant(args.instrument, champ)

    # Per-day histogram windows (full-year global window is too wide / RAM heavy)
    atr_history: list[float] = []
    trade_rows: list[dict] = []

    for day in sorted(days):
        d = days[day]
        attach_cvd(d)
        prices, sizes, stamps = d["last"], d["vol"], d["ts"]
        if len(prices) < 100:
            continue
        day_date = date.fromisoformat(day)
        base, size = price_window(
            int(prices.min()), int(prices.max()), pad_ticks=2000
        )
        if prices.min() < base or prices.max() >= base + size:
            print(f"{day}: skip histogram window")
            continue

        poc, vah, val = build_profile(prices, sizes, base, size)
        day_ids = np.zeros(len(prices), dtype=np.int32)
        day_atr = session_mean_atr_ticks(prices, stamps)
        es = timestamp_100ns(
            datetime.combine(day_date, clock(10, 15), tzinfo=EASTERN)
        )
        ee = timestamp_100ns(
            datetime.combine(day_date, clock(15, 0), tzinfo=EASTERN)
        )
        fl = timestamp_100ns(
            datetime.combine(day_date, clock(16, 0), tzinfo=EASTERN)
        )
        entry_ok = np.ones(len(prices), dtype=np.int8)
        if variant.no_friday and day_date.weekday() == 4:
            entry_ok[:] = 0

        lookback_n = int(variant.atr_lookback_days or 0)
        if variant.atr_mult > 0 and lookback_n > 0:
            if len(atr_history) < lookback_n:
                atr_history.append(float(day_atr))
                print(f"{day}: warm ATR ({len(atr_history)}/{lookback_n})")
                continue
            look = int(round(float(np.mean(atr_history[-lookback_n:]))))
            atr = np.full(len(prices), look, dtype=np.int32)
        else:
            atr = np.zeros(len(prices), dtype=np.int32)

        trades, _ = simulate(
            stamps, prices, poc, vah, val, day_ids,
            es, ee, fl, 0,
            variant.stop_ticks, variant.lots, variant.tp1_ticks,
            variant.use_poc_rung, variant.use_opp_rung, variant.runner_ticks,
            variant.min_poc_dist, variant.move_be, variant.trail_ticks,
            atr, float(variant.atr_mult),
            int(champ["tp1_min_ticks"]),
            int(variant.tp1_max_ticks or champ["tp1_max_ticks"]),
            int(variant.tp2_ticks), 1 if variant.tp2_at_poc else 0,
            int(variant.tp1_lots or 1),
            entry_ok,
            int(variant.opp_pull_ticks or 0),
            1 if variant.be_on_poc else 0,
            int(tick_cents), int(COMMISSION_CENTS),
        )
        atr_history.append(float(day_atr))

        for t in trades:
            entry_stamp = int(t[0])
            entry_px = int(t[1])
            direction = int(t[2])
            net = int(t[NET_COL])
            i = find_entry_index(stamps, entry_stamp)
            row = {
                "date": day,
                "entry_et": from_100ns(entry_stamp).astimezone(EASTERN).isoformat(),
                "direction": "long" if direction > 0 else "short",
                "entry_px": entry_px / 4.0,
                "net": net,
                "cvd": float(d["cvd"][i]),
            }
            for secs in SLOPE_WINDOWS:
                slope = cvd_slope(d["cvd"], stamps, i, secs)
                aligned = (
                    (direction > 0 and slope > 0)
                    or (direction < 0 and slope < 0)
                )
                row[f"slope_{secs}"] = slope
                row[f"slope_{secs}_aligned"] = bool(aligned)
            for secs in SWING_WINDOWS:
                row[f"div_{secs}"] = swing_divergence(
                    prices, d["cvd"], stamps, i,
                    direction=direction, swing_secs=secs,
                )
            trade_rows.append(row)
        print(f"{day}: {len(trades)} trades (cum {len(trade_rows)})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "trades_cvd.csv"
    if trade_rows:
        keys = list(trade_rows[0].keys())
        with out_csv.open("w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for r in trade_rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")

    print(f"\n=== {variant.name} · {len(trade_rows)} trades ===")
    print_summary(summarize(trade_rows, "all trades"))

    all_buckets: dict[str, list] = {}
    # Primary focus: 5-minute slope + matching swing
    for secs in SLOPE_WINDOWS:
        label = f"{secs // 60}m" if secs >= 60 else f"{secs}s"
        print(f"\n-- CVD slope {label} ({secs}s) --")
        slope_key = f"slope_{secs}_aligned"
        # pair with closest swing window
        swing = min(SWING_WINDOWS, key=lambda s: abs(s - secs))
        div_key = f"div_{swing}"
        buckets = score_filters(trade_rows, slope_key, div_key)
        for b in buckets:
            print_summary(b)
        all_buckets[f"slope_{secs}_div_{swing}"] = buckets

    # Extra: pure 5m slope filter highlight
    print("\n-- highlight: 5m CVD slope only --")
    for b in (
        summarize(trade_rows, "all"),
        summarize(
            [r for r in trade_rows if r.get("slope_300_aligned")],
            "5m slope aligned",
        ),
        summarize(
            [r for r in trade_rows if not r.get("slope_300_aligned")],
            "5m slope opposed",
        ),
    ):
        print_summary(b)

    summary = {
        "variant": variant.name,
        "instrument": args.instrument,
        "sources": [str(p) for p in args.src],
        "start": args.start,
        "end": args.end,
        "tz": args.tz,
        "rth_only": not args.all_hours,
        "n_trades": len(trade_rows),
        "slope_windows_secs": list(SLOPE_WINDOWS),
        "swing_windows_secs": list(SWING_WINDOWS),
        "buckets": all_buckets,
        "trades_csv": str(out_csv),
        "note": (
            "Lee-Ready CVD from raw bid/last/ask/volume. "
            "Primary interest: 5-minute (300s) CVD slope alignment at entry."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_csv}")
    print(f"wrote {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
