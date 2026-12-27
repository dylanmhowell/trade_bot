"""Red-day patterns + ATR regime compare across session datasets."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sweep import _eastern_stamp_fields, atr_15m_ticks, load_sessions

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OUT = Path("output/diag_regime")


def session_atr_stats(sessions_dir: Path) -> pd.DataFrame:
    sel = load_sessions(sessions_dir / "manifest.json", None)
    rows = []
    for i, s in enumerate(sel, 1):
        day = s["date_eastern"]
        data = np.load(sessions_dir / s["file"])
        prices = np.ascontiguousarray(data["last"], dtype=np.int32)
        stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
        day_ids, minutes, rth = _eastern_stamp_fields(stamps)
        if not rth.any():
            continue
        # ATR on full series (uses RTH internally), then take RTH warm values
        atr = atr_15m_ticks(prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth)
        atr_rth = atr[rth]
        atr_rth = atr_rth[atr_rth > 0]
        if len(atr_rth) == 0:
            continue
        px = prices[rth]
        rows.append({
            "day": day,
            "dow": datetime.fromisoformat(day).weekday(),
            "atr_mean_pts": float(atr_rth.mean()) / 4.0,
            "atr_med_pts": float(np.median(atr_rth)) / 4.0,
            "atr_p90_pts": float(np.percentile(atr_rth, 90)) / 4.0,
            "day_range_pts": float(int(px.max()) - int(px.min())) / 4.0,
        })
        if i % 10 == 0:
            print(f"  [{i}/{len(sel)}] {day}", flush=True)
    return pd.DataFrame(rows)


def analyze_equity(path: Path, variant: str, label: str, out: Path = OUT, fill: str = "touch"):
    df = pd.read_csv(path)
    df = df[df["variant"] == variant].copy()
    if "fill" in df.columns:
        df = df[df["fill"] == fill].copy()
    if df.empty:
        print(f"\n=== {label}: no rows for {variant} ===")
        return None
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.day_name()
    df["dow_i"] = df["date"].dt.weekday
    df["red"] = df["day_pnl"] < 0
    print(f"\n=== {label} | {variant} ===")
    print(
        f"days={len(df)} red={int(df['red'].sum())} ({df['red'].mean()*100:.0f}%) "
        f"net=${df['day_pnl'].sum():,.0f} mean=${df['day_pnl'].mean():.1f}"
    )
    by = df.groupby("dow_i").agg(
        days=("day_pnl", "count"),
        red_pct=("red", "mean"),
        mean_pnl=("day_pnl", "mean"),
        sum_pnl=("day_pnl", "sum"),
        worst=("day_pnl", "min"),
    )
    by.index = [DOW[i] for i in by.index]
    print(by.round({"red_pct": 3, "mean_pnl": 1, "sum_pnl": 1, "worst": 1}).to_string())

    streaks = []
    cur = 0
    for red in df["red"]:
        if red:
            cur += 1
        else:
            if cur:
                streaks.append(cur)
            cur = 0
    if cur:
        streaks.append(cur)
    if streaks:
        print(
            f"red streaks: max={max(streaks)} mean={np.mean(streaks):.1f} "
            f"n={len(streaks)}"
        )
    worst = df.nsmallest(5, "day_pnl")[["date", "dow", "day_pnl", "cum_pnl"]]
    print("worst days:")
    print(worst.to_string(index=False))
    df.to_csv(out / f"equity_{label}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--equity", nargs="+", type=Path,
        help="daily_equity.csv files produced by sweep.py",
    )
    ap.add_argument("--variant", default="TP1_40_be_tp1_push25pt",
                    help="sweep variant to analyze in --equity files")
    ap.add_argument("--fill", choices=("touch", "trade_through"), default="touch",
                    help="fill model to analyze when equity files contain both")
    ap.add_argument("--sessions", nargs="+", type=Path,
                    help="session directories for ATR comparison")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for p in args.equity or []:
        analyze_equity(p, args.variant, p.resolve().parent.name, out=out, fill=args.fill)

    print("\n\n######## ATR REGIME COMPARE ########")
    paths = args.sessions
    if paths is None:
        paths = [
            Path("output/datasets/tick_2026-06-15_to_2026-09-10"),
            Path("output/datasets/tick_2026-01-23_to_2026-03-11"),
            Path("output/datasets/tick_2026-10-01_to_2026-10-26"),
            Path("output/datasets/tick_2026-10-26_to_2026-11-13"),
        ]
    datasets = [(path.resolve().name, path) for path in paths]
    summaries = []
    for label, path in datasets:
        if not (path / "manifest.json").exists():
            print(f"missing {path}")
            continue
        print(f"\ncomputing ATR: {label} ...", flush=True)
        df = session_atr_stats(path)
        if df.empty:
            print("  no RTH days")
            continue
        df.to_csv(out / f"atr_{label}.csv", index=False)
        summaries.append({
            "dataset": label,
            "days": len(df),
            "atr_mean_pt": df.atr_mean_pts.mean(),
            "atr_med_pt": df.atr_med_pts.median(),
            "atr_p90_pt": df.atr_p90_pts.mean(),
            "day_range_pt": df.day_range_pts.mean(),
        })
        print(
            f"  days={len(df)} ATR mean/med="
            f"{df.atr_mean_pts.mean():.1f}/{df.atr_med_pts.median():.1f}pt  "
            f"p90={df.atr_p90_pts.mean():.1f}  range={df.day_range_pts.mean():.1f}pt"
        )
        dow = df.groupby("dow").agg(
            n=("atr_mean_pts", "count"),
            atr=("atr_mean_pts", "mean"),
            rng=("day_range_pts", "mean"),
        )
        dow.index = [DOW[i] for i in dow.index]
        print(dow.round(1).to_string())

    if summaries:
        print("\n=== ATR SUMMARY ===")
        print(pd.DataFrame(summaries).round(1).to_string(index=False))
        pd.DataFrame(summaries).to_csv(out / "atr_summary.csv", index=False)


if __name__ == "__main__":
    main()
