"""Re-check balanced ORB ATR variants on MNQ tick session datasets.

Computes prior-day ATR from the tick tape itself (so Oct/Nov 2026 works even
when NQ day_features end earlier). Entry/exit path is tick-exact (last prints).

Default variants (from 1s balanced screen):
  1) long  1.5× prior 5m ATR, hold to close
  2) long  0.5× prior 5m ATR, TP 2R
  3) short 0.5× prior 5m ATR, TP 1R

Example:
  python verify_orb_atr_ticks.py --out output/orb_atr_tick_verify
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from day_features import (
    IB_END_MIN,
    RTH_END_MIN,
    RTH_START_MIN,
    TICK_PTS,
    _atr_feature_pair,
    _eastern_minute_and_day,
    load_session_npz,
    ticks_to_pts,
)
from sweep_orb_atr import Variant, simulate_trade, _stats


DEFAULT_VARIANTS = [
    Variant("atr_5m_mean_pts", 1.5, "long", "close"),
    Variant("atr_5m_mean_pts", 0.5, "long", "tp", tp_r=2.0),
    Variant("atr_5m_mean_pts", 0.5, "short", "tp", tp_r=1.0),
]


def discover_mnq_tick_dirs(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        name = p.name
        if not name.startswith("tick_"):
            continue
        if "mes" in name:
            continue
        if (p / "manifest.json").exists():
            out.append(p)
    return out


def iter_session_files(sessions_dir: Path) -> list[tuple[str, Path]]:
    man = json.loads((sessions_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for row in man.get("sessions", []):
        if not row.get("include_in_primary", True):
            continue
        day = row.get("date_eastern") or row.get("date")
        rel = row.get("file")
        if not day or not rel:
            continue
        path = sessions_dir / rel
        if path.exists():
            rows.append((str(day), path))
    return rows


def session_to_rth_arrays(path: Path) -> Optional[dict]:
    stamps, last, _vol = load_session_npz(path)
    if last.size == 0:
        return None
    days, minutes = _eastern_minute_and_day(stamps)
    # second-of-day from stamps
    import pandas as pd
    from day_features import EASTERN

    idx = pd.to_datetime(stamps // 10, unit="us", utc=True).tz_convert(EASTERN)
    secs = (idx.hour * 3600 + idx.minute * 60 + idx.second).to_numpy(dtype=np.int32)
    rth = (minutes >= RTH_START_MIN) & (minutes < RTH_END_MIN)
    if not np.any(rth):
        return None
    minutes = minutes[rth]
    secs = secs[rth]
    last = last[rth].astype(np.float64)
    days = days[rth]
    # dominant Eastern day
    uniq, counts = np.unique(days, return_counts=True)
    day_key = int(uniq[int(np.argmax(counts))])
    mask = days == day_key
    minutes = minutes[mask]
    secs = secs[mask]
    last = last[mask]
    order = np.argsort(secs, kind="mergesort")
    minutes = minutes[order]
    secs = secs[order]
    last = last[order]
    return {
        "day_key": day_key,
        "minute": minutes,
        "sec": secs,
        "high": last,
        "low": last,
        "close": last,
    }


def day_atr_from_rth(minute: np.ndarray, px: np.ndarray) -> dict:
    mean5, last5 = _atr_feature_pair(minute, px, px, px, 5)
    mean15, last15 = _atr_feature_pair(minute, px, px, px, 15)
    return {
        "atr_5m_mean_pts": ticks_to_pts(mean5),
        "atr_5m_atr14_pts": ticks_to_pts(last5),
        "atr_15m_mean_pts": ticks_to_pts(mean15),
        "atr_15m_atr14_pts": ticks_to_pts(last15),
    }


def extract_tick_entry(
    *,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    minute: np.ndarray,
    min_ib_ticks: int,
) -> Optional[dict]:
    """First IB break; keep full tick path after entry (no downsample)."""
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
            return None
        if up:
            side, entry, entry_pos = 1, ib_high, j
            break
        if dn:
            side, entry, entry_pos = -1, ib_low, j
            break
    if side == 0 or entry is None or entry_pos is None:
        return None
    idx = post_idx[entry_pos:]
    return {
        "side": side,
        "entry_ticks": float(entry),
        "ib_range_ticks": float(ib_range),
        "high": high[idx].astype(np.float64),
        "low": low[idx].astype(np.float64),
        "close": close[idx].astype(np.float64),
    }


def collect_tick_events(
    sessions_dirs: list[Path],
    *,
    min_ib_pts: float,
) -> list[dict]:
    min_ib_ticks = int(round(min_ib_pts / TICK_PTS))
    # Gather per-day atr + entry; later sessions overwrite earlier on same date.
    by_day: dict[str, dict] = {}
    for sessions_dir in sessions_dirs:
        for day, path in iter_session_files(sessions_dir):
            arr = session_to_rth_arrays(path)
            if arr is None:
                continue
            atr = day_atr_from_rth(arr["minute"], arr["close"])
            ev = extract_tick_entry(
                high=arr["high"],
                low=arr["low"],
                close=arr["close"],
                minute=arr["minute"],
                min_ib_ticks=min_ib_ticks,
            )
            by_day[day] = {
                "date": day,
                "dataset": sessions_dir.name,
                "atr": atr,
                "event": ev,
            }
            print(f"  {sessions_dir.name} {day} side={None if ev is None else ev['side']}", flush=True)

    # Attach prior ATR in calendar order (skip if previous session is stale).
    days = sorted(by_day)
    events: list[dict] = []
    for i, day in enumerate(days):
        row = by_day[day]
        if row["event"] is None or i == 0:
            continue
        prev_day = days[i - 1]
        gap = (pd.Timestamp(day) - pd.Timestamp(prev_day)).days
        if gap > 5:
            continue
        prev = by_day[prev_day]["atr"]
        a5 = prev.get("atr_5m_mean_pts")
        a15 = prev.get("atr_15m_mean_pts")
        if a5 is None and a15 is None:
            continue
        ev = dict(row["event"])
        ev.update(
            {
                "date": day,
                "dataset": row["dataset"],
                "prior_atr_5m_mean_pts": a5,
                "prior_atr_15m_mean_pts": a15,
            }
        )
        events.append(ev)
    return events


def run_variant_on_events(events: list[dict], variant: Variant) -> dict:
    atr_key = (
        "prior_atr_5m_mean_pts"
        if variant.atr_source == "atr_5m_mean_pts"
        else "prior_atr_15m_mean_pts"
    )
    rows = []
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
        if stop_dist < 4:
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
        r_mult = float(pnl_ticks) / stop_dist
        exits[reason] = exits.get(reason, 0) + 1
        rows.append(
            {
                "date": ev["date"],
                "dataset": ev["dataset"],
                "side": "long" if side == 1 else "short",
                "pnl_pts": pnl_pts,
                "r_multiple": r_mult,
                "exit": reason,
                "atr_pts": atr_pts,
                "stop_pts": ticks_to_pts(stop_dist),
            }
        )

    pnls = [r["pnl_pts"] for r in rows]
    rs = [r["r_multiple"] for r in rows]
    s = _stats(pnls)
    r = _stats(rs)
    by_ds = {}
    for r0 in rows:
        by_ds.setdefault(r0["dataset"], []).append(r0["pnl_pts"])
    per_dataset = {
        ds: _stats(vals) for ds, vals in sorted(by_ds.items())
    }
    return {
        "variant": variant.name,
        "n": s["n"],
        "win_rate": s["win_rate"],
        "expectancy_pts": s["expectancy_pts"],
        "sum_pts": s["sum_pts"],
        "expectancy_r": r["expectancy_pts"],
        "sum_r": r["sum_pts"],
        "profit_factor": s["profit_factor"],
        "p5_pts": s["p5_pts"],
        "exits": exits,
        "per_dataset": per_dataset,
        "trades": rows,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify ORB ATR variants on tick data")
    ap.add_argument(
        "--datasets-root",
        type=Path,
        default=Path("output/datasets"),
    )
    ap.add_argument(
        "--sessions",
        type=Path,
        nargs="*",
        default=None,
        help="optional explicit tick dataset folders",
    )
    ap.add_argument("--out", type=Path, default=Path("output/orb_atr_tick_verify"))
    ap.add_argument("--min-ib", type=float, default=5.0)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    dirs = args.sessions or discover_mnq_tick_dirs(args.datasets_root)
    if not dirs:
        raise SystemExit("no MNQ tick datasets found")
    print("datasets:", ", ".join(d.name for d in dirs), flush=True)

    print("collecting tick events…", flush=True)
    events = collect_tick_events(dirs, min_ib_pts=args.min_ib)
    print(
        f"events={len(events)} "
        f"long={sum(1 for e in events if e['side']==1)} "
        f"short={sum(1 for e in events if e['side']==-1)}",
        flush=True,
    )

    results = []
    all_trades = []
    for variant in DEFAULT_VARIANTS:
        print(f"running {variant.name}…", flush=True)
        res = run_variant_on_events(events, variant)
        results.append({k: v for k, v in res.items() if k != "trades"})
        for t in res["trades"]:
            t2 = dict(t)
            t2["variant"] = variant.name
            all_trades.append(t2)
        print(
            f"  n={res['n']} wr={res['win_rate']} expR={res['expectancy_r']} "
            f"expPts={res['expectancy_pts']} pf={res['profit_factor']} exits={res['exits']}",
            flush=True,
        )

    (args.out / "summary.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    if all_trades:
        fields = list(all_trades[0].keys())
        with (args.out / "trades.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_trades)

    # Flat per-dataset table
    flat = []
    for res in results:
        for ds, st in res["per_dataset"].items():
            flat.append(
                {
                    "variant": res["variant"],
                    "dataset": ds,
                    **st,
                }
            )
    if flat:
        with (args.out / "by_dataset.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)

    meta = {
        "datasets": [d.name for d in dirs],
        "n_events": len(events),
        "variants": [v.name for v in DEFAULT_VARIANTS],
        "min_ib_pts": args.min_ib,
        "caveat": (
            "Tick last-print path; prior ATR from previous tick session in pooled "
            "calendar; gaps between datasets mean first day of each isolated span "
            "is skipped; not a continuous multi-year tape."
        ),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
