"""Screen basic IB / ORB theories on day_features CSV (no path replay).

These are idea screens, not tick-proof edges. Single-sided IB breaks are the
most informative row type: on high-only (low-only) days a long (short) with
stop at the far IB rail was never stopped out after 10:30 on the 1s extremes
that built the CSV. Fill is assumed at the broken IB rail → optimistic.

Default IS/OOS split matches the project's NQ study window:
  IS  = date < 2022-01-01
  OOS = date >= 2022-01-01

Example:
  python screen_ib_theories.py --csv output/day_features_nq.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

IS_END = "2022-01-01"
MIN_IB_PTS = 5.0
MIN_PRINTS = 500


def load_features(path: Path, *, min_ib: float, min_prints: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["ib_mid_pts"] = (df["ib_high_pts"] + df["ib_low_pts"]) / 2.0
    df["expansion"] = np.where(
        df["ib_range_pts"] > 0,
        df["day_range_pts"] / df["ib_range_pts"],
        np.nan,
    )
    df["ok"] = (df["ib_range_pts"] >= min_ib) & (df["n_prints"] >= min_prints)
    df["split"] = np.where(df["date"] < IS_END, "IS", "OOS")
    return df


def _stats(pnl: pd.Series) -> dict:
    pnl = pnl.dropna()
    n = int(len(pnl))
    if n == 0:
        return {
            "n": 0,
            "win_rate": None,
            "expectancy_pts": None,
            "sum_pts": None,
            "median_pts": None,
            "p5_pts": None,
            "p95_pts": None,
            "profit_factor": None,
        }
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    pf = (
        (gross_win / gross_loss)
        if gross_loss > 0
        else (float("inf") if gross_win > 0 else None)
    )
    return {
        "n": n,
        "win_rate": float((pnl > 0).mean()),
        "expectancy_pts": float(pnl.mean()),
        "sum_pts": float(pnl.sum()),
        "median_pts": float(pnl.median()),
        "p5_pts": float(pnl.quantile(0.05)),
        "p95_pts": float(pnl.quantile(0.95)),
        "profit_factor": pf,
    }


def theory_orb_with_assumed_stops(df: pd.DataFrame) -> pd.DataFrame:
    """ORB proxy without look-ahead: single-sided → hold close; both → -1R stop.

    Still path-blind (does not know which side broke first on 'both' days).
    """
    rows = []
    for _, r in df[df["ok"] & df["ib_break"].isin(["high", "low", "both"])].iterrows():
        ib = float(r["ib_range_pts"])
        if r["ib_break"] == "high":
            pnl = float(r["rth_close_pts"] - r["ib_high_pts"])
            side = "long"
        elif r["ib_break"] == "low":
            pnl = float(r["ib_low_pts"] - r["rth_close_pts"])
            side = "short"
        else:
            pnl = -ib
            side = "stopped"
        rows.append(
            {
                **r.to_dict(),
                "side": side,
                "pnl_pts": pnl,
                "r_multiple": pnl / ib if ib else None,
                "theory": "orb_assumed_stops",
            }
        )
    return pd.DataFrame(rows)


def theory_orb_continuation(df: pd.DataFrame) -> pd.DataFrame:
    """LOOK-AHEAD screen: only single-sided days (survivors to close).

    Useful upper bound, not a tradable rule — you only know 'single-sided'
    at the close.
    """
    rows = []
    high = df[df["ok"] & (df["ib_break"] == "high")].copy()
    high["side"] = "long"
    high["entry"] = high["ib_high_pts"]
    high["stop"] = high["ib_low_pts"]
    high["pnl_pts"] = high["rth_close_pts"] - high["entry"]
    high["r_multiple"] = high["pnl_pts"] / high["ib_range_pts"]

    low = df[df["ok"] & (df["ib_break"] == "low")].copy()
    low["side"] = "short"
    low["entry"] = low["ib_low_pts"]
    low["stop"] = low["ib_high_pts"]
    low["pnl_pts"] = low["entry"] - low["rth_close_pts"]
    low["r_multiple"] = low["pnl_pts"] / low["ib_range_pts"]

    trades = pd.concat([high, low], ignore_index=True)
    trades["theory"] = "orb_continuation_close"
    return trades


def theory_orb_1r_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Same entries; target = 1R beyond IB (using day extremes as path proxy).

    Long: win if rth_high >= ib_high + ib_range before close semantics:
      - if day_high reaches +1R → +1R (assume target hit)
      - else pnl = close - entry (still never stopped on single-sided days)
    This is still optimistic on target-before-anything-else ordering.
    """
    rows = []
    high = df[df["ok"] & (df["ib_break"] == "high")].copy()
    target = high["ib_high_pts"] + high["ib_range_pts"]
    hit = high["rth_high_pts"] >= target
    high["pnl_pts"] = np.where(hit, high["ib_range_pts"], high["rth_close_pts"] - high["ib_high_pts"])
    high["side"] = "long"
    high["r_multiple"] = high["pnl_pts"] / high["ib_range_pts"]

    low = df[df["ok"] & (df["ib_break"] == "low")].copy()
    target = low["ib_low_pts"] - low["ib_range_pts"]
    hit = low["rth_low_pts"] <= target
    low["pnl_pts"] = np.where(hit, low["ib_range_pts"], low["ib_low_pts"] - low["rth_close_pts"])
    low["side"] = "short"
    low["r_multiple"] = low["pnl_pts"] / low["ib_range_pts"]

    trades = pd.concat([high, low], ignore_index=True)
    trades["theory"] = "orb_1r_proxy"
    return trades


def theory_fade_both(df: pd.DataFrame) -> pd.DataFrame:
    """Both-sides day → fade from RTH open toward IB mid, exit at close (proxy)."""
    both = df[df["ok"] & (df["ib_break"] == "both")].copy()
    above = both["rth_open_pts"] >= both["ib_mid_pts"]
    both["side"] = np.where(above, "short", "long")
    both["pnl_pts"] = np.where(
        above,
        both["rth_open_pts"] - both["rth_close_pts"],
        both["rth_close_pts"] - both["rth_open_pts"],
    )
    both["r_multiple"] = both["pnl_pts"] / both["ib_range_pts"]
    both["theory"] = "fade_both_open_to_close"
    return both


def apply_filters(trades: pd.DataFrame, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Variant filters commonly used in ORB screens."""
    extra_cols = ["date", "atr_15m_mean_pts", "dow"]
    # Only merge columns the trades frame doesn't already carry.
    have = set(trades.columns)
    extra_cols = [c for c in extra_cols if c == "date" or c not in have]
    base = trades.merge(df[extra_cols], on="date", how="left")

    ib = base["ib_range_pts"]
    atr = base["atr_15m_mean_pts"]
    q33, q66 = ib.quantile(0.33), ib.quantile(0.66)

    return {
        "all": base,
        "narrow_ib": base[ib <= q33],
        "mid_ib": base[(ib > q33) & (ib <= q66)],
        "wide_ib": base[ib > q66],
        "atr_warm": base[atr.notna() & (atr >= atr.median())],
        "atr_quiet": base[atr.notna() & (atr < atr.median())],
        "mon_thu": base[base["dow"].isin([0, 1, 2, 3])],
        "friday": base[base["dow"] == 4],
    }


def summarize(trades: pd.DataFrame, label: str) -> list[dict]:
    out = []
    for split in ("IS", "OOS", "ALL"):
        part = trades if split == "ALL" else trades[trades["split"] == split]
        s = _stats(part["pnl_pts"])
        r = _stats(part["r_multiple"]) if "r_multiple" in part.columns else {}
        out.append(
            {
                "theory": label,
                "split": split,
                "n": s["n"],
                "win_rate": s["win_rate"],
                "expectancy_pts": s["expectancy_pts"],
                "sum_pts": s["sum_pts"],
                "median_pts": s["median_pts"],
                "p5_pts": s["p5_pts"],
                "profit_factor": s["profit_factor"],
                "expectancy_r": r.get("expectancy_pts"),
                "sum_r": r.get("sum_pts"),
            }
        )
    return out


def equity_curve(trades: pd.DataFrame) -> pd.DataFrame:
    t = trades.sort_values("date").copy()
    t["cum_pts"] = t["pnl_pts"].cumsum()
    return t[["date", "split", "pnl_pts", "cum_pts", "side", "theory"]]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Screen IB theories on day_features CSV")
    ap.add_argument("--csv", type=Path, default=Path("output/day_features_nq.csv"))
    ap.add_argument("--out", type=Path, default=Path("output/ib_theory_screen"))
    ap.add_argument("--min-ib", type=float, default=MIN_IB_PTS)
    ap.add_argument("--min-prints", type=int, default=MIN_PRINTS)
    args = ap.parse_args(argv)

    df = load_features(args.csv, min_ib=args.min_ib, min_prints=args.min_prints)
    args.out.mkdir(parents=True, exist_ok=True)

    theories = {
        "orb_assumed_stops": theory_orb_with_assumed_stops(df),
        "orb_continuation_close": theory_orb_continuation(df),
        "orb_1r_proxy": theory_orb_1r_proxy(df),
        "fade_both_open_to_close": theory_fade_both(df),
    }

    summary_rows: list[dict] = []
    filter_rows: list[dict] = []
    curves = {}

    # Baseline day-type counts
    day_counts = (
        df[df["ok"]]
        .groupby(["split", "ib_break"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    day_counts.to_csv(args.out / "day_type_counts.csv", index=False)

    for name, trades in theories.items():
        if trades.empty:
            continue
        summary_rows.extend(summarize(trades, name))
        curves[name] = equity_curve(trades)
        curves[name].to_csv(args.out / f"equity_{name}.csv", index=False)

        for filt_name, subset in apply_filters(trades, df).items():
            for row in summarize(subset, f"{name}::{filt_name}"):
                row["filter"] = filt_name
                filter_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    filters = pd.DataFrame(filter_rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    filters.to_csv(args.out / "summary_by_filter.csv", index=False)

    # Rank OOS expectancy for continuation variants
    oos = filters[filters["split"] == "OOS"].copy()
    oos = oos[oos["n"] >= 40].sort_values("expectancy_pts", ascending=False)
    oos.to_csv(args.out / "oos_ranked.csv", index=False)

    payload = {
        "csv": str(args.csv),
        "rows_total": int(len(df)),
        "rows_ok": int(df["ok"].sum()),
        "is_end": IS_END,
        "min_ib_pts": args.min_ib,
        "min_prints": args.min_prints,
        "caveat": (
            "Optimistic fill at IB rail; single-sided stop never tagged in CSV; "
            "1R proxy assumes target before adverse excursion; not tick-proof."
        ),
    }
    (args.out / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Day types (ok rows) ===")
    print(day_counts.pivot(index="ib_break", columns="split", values="n").fillna(0).astype(int))
    print("\n=== Core theories ===")
    show = summary.copy()
    for c in ("win_rate", "expectancy_pts", "sum_pts", "expectancy_r", "profit_factor"):
        if c in show.columns:
            show[c] = show[c].map(lambda x: None if pd.isna(x) else round(float(x), 3))
    print(show.to_string(index=False))
    print("\n=== Top OOS filters (n>=40) ===")
    top = oos.head(12).copy()
    for c in ("win_rate", "expectancy_pts", "sum_pts", "expectancy_r", "profit_factor"):
        if c in top.columns:
            top[c] = top[c].map(lambda x: None if pd.isna(x) else round(float(x), 3))
    print(top[["theory", "filter", "n", "win_rate", "expectancy_pts", "sum_pts", "expectancy_r", "profit_factor"]].to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
