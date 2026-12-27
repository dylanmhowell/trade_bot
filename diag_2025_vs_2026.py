"""Diagnose why 2025 OHLCV underperforms 2026 tick sessions for VA strategy."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from instruments import price_window
from sweep import (
    BASE,
    COMMISSION_CENTS,
    SIZE,
    TICK_CENTS,
    _eastern_stamp_fields,
    EASTERN,
    ENTRY_END,
    LEG_R0,
    LEG_T0,
    MAX_LOTS,
    NET_COL,
    RTH_END,
    REASONS,
    STAT0,
    Variant,
    clock,
    from_100ns,
    load_sessions,
    rth_profile_for_session,
    simulate,
    timestamp_100ns,
)

BASE_OUT = Path("output/diag_2025_vs_2026")


VARIANTS = [
    Variant(
        name="K_two_lot_60",
        stop_ticks=240, lots=2, tp1_ticks=80,
        use_poc_rung=False, use_opp_rung=True, runner_ticks=0,
    ),
    Variant(
        name="TP1_40pt",
        stop_ticks=240, lots=2, tp1_ticks=160,
        use_poc_rung=False, use_opp_rung=True, runner_ticks=0,
    ),
    Variant(
        name="TP1_40_be_tp1_push25pt",
        stop_ticks=240, lots=2, tp1_ticks=160,
        use_poc_rung=False, use_opp_rung=True, runner_ticks=0,
        move_be=True, opp_pull_ticks=-100,
    ),
]


def run_trades(sessions_dir: Path, variant: Variant, limit: int | None = None):
    sel = load_sessions(sessions_dir / "manifest.json", limit)
    rows = []
    day_stats = []
    skipped = 0
    for s in sel:
        day = s["date_eastern"]
        data = np.load(sessions_dir / s["file"])
        prices = np.ascontiguousarray(data["last"], dtype=np.int32)
        stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
        sizes = np.ascontiguousarray(data["volume"], dtype=np.int64)
        day_ids, _, rth_mask = _eastern_stamp_fields(stamps)
        date = datetime.fromisoformat(day).date()
        es = timestamp_100ns(datetime.combine(
            date, clock(variant.entry_hour, variant.entry_minute), tzinfo=EASTERN))
        ee = timestamp_100ns(datetime.combine(date, ENTRY_END, tzinfo=EASTERN))
        fl = timestamp_100ns(datetime.combine(date, RTH_END, tzinfo=EASTERN))
        base, size = BASE, SIZE
        rth_prices = prices[rth_mask]
        if len(rth_prices) and (rth_prices.min() < base or rth_prices.max() >= base + size):
            base, size = price_window(int(rth_prices.min()), int(rth_prices.max()))
        try:
            poc, vah, val = rth_profile_for_session(
                prices, sizes, stamps, base=base, size=size, rth_mask=rth_mask
            )
        except ValueError:
            skipped += 1
            continue

        atr = np.zeros(len(prices), dtype=np.int32)
        trades, summary = simulate(
            stamps, prices, poc, vah, val, day_ids,
            es, ee, fl, 0,
            variant.stop_ticks, variant.lots, variant.tp1_ticks,
            variant.use_poc_rung, variant.use_opp_rung, variant.runner_ticks,
            variant.min_poc_dist, variant.move_be, variant.trail_ticks,
            atr, 0.0, 60, 200, 0, 0, 1,
            np.ones(len(prices), dtype=np.int8),
            int(getattr(variant, "opp_pull_ticks", 0) or 0),
            1 if getattr(variant, "be_on_poc", False) else 0,
            int(TICK_CENTS), int(COMMISSION_CENTS),
        )

        rth_px = prices[rth_mask]
        day_range = (int(rth_px.max()) - int(rth_px.min())) / 4.0 if len(rth_px) else None

        # VA width near mid-session (use last RTH profile values)
        va_w = None
        if len(rth_px):
            # developing profile at last RTH bar index
            idx = np.flatnonzero(rth_mask)[-1]
            va_w = (int(vah[idx]) - int(val[idx])) / 4.0

        day_net = 0
        for t in trades:
            net = int(t[NET_COL])
            day_net += net
            reasons = []
            for k in range(MAX_LOTS):
                if int(t[LEG_T0 + k]) < 0:
                    continue
                rid = int(t[LEG_R0 + k])
                reasons.append(REASONS.get(rid, str(rid)))
            entry_ts = from_100ns(int(t[0])).astimezone(EASTERN)
            rows.append({
                "day": day,
                "entry_et": entry_ts.strftime("%H:%M:%S"),
                "entry_hour": entry_ts.hour,
                "dir": int(t[2]),
                "net": net / 100.0,
                "win": net > 0,
                "reasons": "|".join(reasons),
                "bpoc": int(t[STAT0]) / 4.0,
                "bvah": int(t[STAT0 + 1]) / 4.0,
                "bval": int(t[STAT0 + 2]) / 4.0,
                "va_width_at_entry": (int(t[STAT0 + 1]) - int(t[STAT0 + 2])) / 4.0,
                "gross": int(t[STAT0 + 3]) / 100.0,
                "comm": int(t[STAT0 + 4]) / 100.0,
            })
        day_stats.append({
            "day": day,
            "n_trades": len(trades),
            "day_net": day_net / 100.0,
            "day_range_pts": day_range,
            "va_width_eod_pts": va_w,
            "skipped": False,
        })
    return pd.DataFrame(rows), pd.DataFrame(day_stats), skipped


def summarize(label: str, trades: pd.DataFrame, days: pd.DataFrame):
    if trades.empty:
        print(f"\n=== {label}: no trades ===")
        return {}
    wins = trades[trades["win"]]
    losses = trades[~trades["win"]]
    # classify by net buckets
    stopish = losses[losses["net"] <= -50]  # roughly full/partial stop territory
    out = {
        "label": label,
        "days": int(days["day"].nunique()) if not days.empty else 0,
        "trades": len(trades),
        "win_rate": float(trades["win"].mean()),
        "net": float(trades["net"].sum()),
        "exp": float(trades["net"].mean()),
        "avg_win": float(wins["net"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losses["net"].mean()) if len(losses) else 0.0,
        "median_win": float(wins["net"].median()) if len(wins) else 0.0,
        "median_loss": float(losses["net"].median()) if len(losses) else 0.0,
        "pct_loss_ge_100": float((losses["net"] <= -100).mean()) if len(losses) else 0.0,
        "pct_loss_ge_200": float((losses["net"] <= -200).mean()) if len(losses) else 0.0,
        "avg_va_width": float(trades["va_width_at_entry"].mean()),
        "med_va_width": float(trades["va_width_at_entry"].median()),
        "avg_day_range": float(days["day_range_pts"].dropna().mean()) if not days.empty else None,
        "long_share": float((trades["dir"] == 1).mean()),
        "long_exp": float(trades.loc[trades["dir"] == 1, "net"].mean()) if (trades["dir"] == 1).any() else None,
        "short_exp": float(trades.loc[trades["dir"] == -1, "net"].mean()) if (trades["dir"] == -1).any() else None,
    }
    # reason mix on losing trades (leg exit kinds)
    reason_c = Counter()
    for r in losses["reasons"]:
        for part in str(r).split("|"):
            reason_c[part] += 1
    out["loss_reason_top"] = reason_c.most_common(6)

    # hour distribution expectancy
    by_h = trades.groupby("entry_hour")["net"].agg(["count", "mean", "sum"])
    out["by_hour"] = by_h
    return out


def print_summary(out: dict):
    if not out:
        return
    print(f"\n=== {out['label']} ===")
    print(
        f"days={out['days']} trades={out['trades']} "
        f"WR={out['win_rate']*100:.1f}% net=${out['net']:,.0f} exp=${out['exp']:.2f}"
    )
    print(
        f"avgW=${out['avg_win']:.2f} avgL=${out['avg_loss']:.2f} "
        f"medW=${out['median_win']:.2f} medL=${out['median_loss']:.2f}"
    )
    print(
        f"loss<=-$100: {out['pct_loss_ge_100']*100:.1f}%  "
        f"loss<=-$200: {out['pct_loss_ge_200']*100:.1f}%"
    )
    print(
        f"VA width avg/med={out['avg_va_width']:.1f}/{out['med_va_width']:.1f}pt  "
        f"day range avg={out['avg_day_range']:.1f}pt"
    )
    long_exp = "n/a" if out["long_exp"] is None else f"${out['long_exp']:.2f}"
    short_exp = "n/a" if out["short_exp"] is None else f"${out['short_exp']:.2f}"
    print(
        f"long%={out['long_share']*100:.1f}%  "
        f"long_exp={long_exp}  short_exp={short_exp}"
    )
    print("loss leg reasons:", out["loss_reason_top"])
    print("by entry hour:\n", out["by_hour"].to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", nargs="+", type=Path,
                    help="MNQ session directories to compare")
    ap.add_argument("--out", type=Path, default=BASE_OUT)
    ap.add_argument("--limit", type=int, help="maximum sessions per dataset")
    args = ap.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sessions:
        datasets = [(path.resolve().name, path) for path in args.sessions]
        if len({name for name, _ in datasets}) != len(datasets):
            ap.error("session directories must have distinct names")
    else:
        datasets = [
            ("2026_tick_primary", Path("output/datasets/tick_2026-06-15_to_2026-09-10")),
            ("2026_tick_oos_oct", Path("output/datasets/tick_2026-10-26_to_2026-11-13")),
            ("2025_ohlcv1s", Path("output/datasets/ohlcv1s_2025-01-01_to_2025-12-31")),
        ]
    # Focus on favorite + controls
    focus = [v for v in VARIANTS if v.name in (
        "K_two_lot_60", "TP1_40pt", "TP1_40_be_tp1_push25pt"
    )]

    all_rows = []
    for ds_name, ds_path in datasets:
        print(f"\n######## DATASET {ds_name} ########", flush=True)
        for v in focus:
            print(f"\n-- {v.name} --", flush=True)
            trades, days, skipped = run_trades(ds_path, v, args.limit)
            print(f"skipped_no_rth={skipped}")
            out = summarize(f"{ds_name} | {v.name}", trades, days)
            print_summary(out)
            if not trades.empty:
                trades = trades.copy()
                trades["dataset"] = ds_name
                trades["variant"] = v.name
                all_rows.append(trades)
            if not days.empty:
                days = days.copy()
                days["dataset"] = ds_name
                days["variant"] = v.name
                days.to_csv(out_dir / f"days_{ds_name}_{v.name}.csv", index=False)

    if all_rows:
        big = pd.concat(all_rows, ignore_index=True)
        big.to_csv(out_dir / "all_trades.csv", index=False)

        # Side-by-side for favorite
        fav = "TP1_40_be_tp1_push25pt"
        print("\n\n######## FAVORITE HEAD-TO-HEAD ########")
        for ds, _ in datasets:
            sub = big[(big["dataset"] == ds) & (big["variant"] == fav)]
            if sub.empty:
                continue
            losses = sub.loc[~sub["win"], "net"]
            p10 = losses.quantile(0.1) if not losses.empty else 0.0
            print(
                f"{ds}: n={len(sub)} WR={sub['win'].mean()*100:.1f}% "
                f"net=${sub['net'].sum():,.0f} exp=${sub['net'].mean():.2f} "
                f"VA={sub['va_width_at_entry'].mean():.1f}pt P10L=${p10:.0f}"
            )

        for ds, _ in datasets:
            print(f"\n######## {ds} MONTHLY NET (favorite) ########")
            sub = big[(big["dataset"] == ds) & (big["variant"] == fav)].copy()
            if not sub.empty:
                sub["month"] = sub["day"].str[:7]
                print(sub.groupby("month")["net"].agg(["count", "sum", "mean"]).to_string())


if __name__ == "__main__":
    main()
