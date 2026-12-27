"""Compare tick fills vs 1s OHLC (H/L path) and 1s close-only on same days.

Expands each 1s bar into a synthetic print path for sweep.simulate:
  up bar (C >= O):   O -> L -> H -> C
  down bar (C < O):  O -> H -> L -> C
Volume is placed on the close only so the developing VA matches close-based
1s bars (what you'd build without ticks). Duplicate prices in a bar are
collapsed so flat seconds stay one print.

Also runs close-only (close print + full bar volume) as a third arm.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from instruments import get_instrument, price_window
from sweep import (
    COMMISSION_CENTS,
    _eastern_stamp_fields,
    EASTERN,
    ENTRY_END,
    NET_COL,
    RTH_END,
    Variant,
    atr_15m_ticks,
    clock,
    load_sessions,
    rth_profile_for_session,
    simulate,
    timestamp_100ns,
)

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


def expand_ohlc_path(
    ts: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OHLC → synthetic ticks; volume on close only."""
    n = len(ts)
    # Worst case 4 prints/bar.
    out_ts = np.empty(n * 4, dtype=np.int64)
    out_px = np.empty(n * 4, dtype=np.int32)
    out_vol = np.empty(n * 4, dtype=np.int64)
    j = 0
    for i in range(n):
        o = int(opens[i])
        h = int(highs[i])
        l = int(lows[i])
        c = int(closes[i])
        v = int(vols[i])
        base = int(ts[i])
        if c >= o:
            seq = (o, l, h, c)
        else:
            seq = (o, h, l, c)
        # Dedup consecutive duplicates; put volume on final print.
        path = [seq[0]]
        for p in seq[1:]:
            if p != path[-1]:
                path.append(p)
        for k, p in enumerate(path):
            out_ts[j] = base + k  # 100ns offsets preserve order
            out_px[j] = p
            out_vol[j] = v if k == len(path) - 1 else 0
            j += 1
    return out_ts[:j].copy(), out_px[:j].copy(), out_vol[:j].copy()


def close_only_arrays(
    ts: np.ndarray, closes: np.ndarray, vols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.ascontiguousarray(ts, dtype=np.int64),
        np.ascontiguousarray(closes, dtype=np.int32),
        np.ascontiguousarray(vols, dtype=np.int64),
    )


def run_series(
    stamps: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    day: str,
    variant: Variant,
    execution_model: int = 0,
    instrument: str = "mnq",
    tick_cents: int | None = None,
):
    day_ids, minutes, rth_mask = _eastern_stamp_fields(stamps)
    date = datetime.fromisoformat(day).date()
    es = timestamp_100ns(datetime.combine(
        date, clock(variant.entry_hour, variant.entry_minute), tzinfo=EASTERN))
    ee = timestamp_100ns(datetime.combine(date, ENTRY_END, tzinfo=EASTERN))
    fl = timestamp_100ns(datetime.combine(date, RTH_END, tzinfo=EASTERN))
    inst = get_instrument(instrument)
    base, size = int(inst["default_base"]), int(inst["default_size"])
    if len(prices) == 0:
        raise ValueError("No ticks found in session")
    rth_prices = prices[rth_mask]
    if len(rth_prices) and (rth_prices.min() < base or rth_prices.max() >= base + size):
        base, size = price_window(int(rth_prices.min()), int(rth_prices.max()))
    poc, vah, val = rth_profile_for_session(
        prices, sizes, stamps, base=base, size=size, rth_mask=rth_mask
    )
    atr = np.zeros(len(prices), dtype=np.int32)
    if variant.atr_mult > 0:
        atr = atr_15m_ticks(
            prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth_mask
        )
    trades, summary = simulate(
        stamps, prices, poc, vah, val, day_ids,
        es, ee, fl, execution_model,
        variant.stop_ticks, variant.lots, variant.tp1_ticks,
        variant.use_poc_rung, variant.use_opp_rung, variant.runner_ticks,
        variant.min_poc_dist, variant.move_be, variant.trail_ticks,
        atr, float(variant.atr_mult), 60, 200, 0, 0, 1,
        np.ones(len(prices), dtype=np.int8),
        int(getattr(variant, "opp_pull_ticks", 0) or 0),
        1 if getattr(variant, "be_on_poc", False) else 0,
        int(inst["tick_cents"] if tick_cents is None else tick_cents),
        int(COMMISSION_CENTS),
    )
    nets = [int(t[NET_COL]) for t in trades]
    return {
        "trades": len(nets),
        "net_cents": int(sum(nets)),
        "net_dollars": sum(nets) / 100.0,
        "wins": sum(1 for x in nets if x > 0),
        "summary_overflow": int(summary[1]),
    }


def summarize(rows: list[dict]) -> dict:
    trades = sum(r["trades"] for r in rows)
    net = sum(r["net_dollars"] for r in rows)
    wins = sum(r["wins"] for r in rows)
    return {
        "days": len(rows),
        "trades": trades,
        "net_dollars": net,
        "win_rate": (wins / trades) if trades else 0.0,
        "expectancy": (net / trades) if trades else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=Path, default=Path("output/datasets/tick_2026-06-15_to_2026-09-10"))
    ap.add_argument(
        "--ohlc",
        type=Path,
        default=Path("output/datasets/ohlcv1s_ohlc_fromticks"),
    )
    ap.add_argument("--out", type=Path, default=Path("output/compare_tick_vs_1s_ohlc"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--instrument", choices=("mnq", "mes"), default=None)
    ap.add_argument(
        "--fill",
        choices=("touch", "trade_through"),
        default="touch",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = 0 if args.fill == "touch" else 1
    tick_man = json.loads((args.ticks / "manifest.json").read_text(encoding="utf-8"))
    detected = str(tick_man.get("instrument") or "mnq").lower()
    instrument = args.instrument or ("mes" if detected.startswith("mes") else "mnq")
    tick_cents = None
    if not args.instrument or args.instrument == detected:
        tick_cents = tick_man.get("tick_cents")
    sel = load_sessions(tick_man, args.limit)
    # Only days present in both manifests.
    ohlc_man = json.loads((args.ohlc / "manifest.json").read_text(encoding="utf-8"))
    ohlc_by_day = {s["date_eastern"]: s for s in ohlc_man["sessions"]}
    sel = [s for s in sel if s["date_eastern"] in ohlc_by_day]
    print(
        f"days={len(sel)} variants={len(VARIANTS)} fill={args.fill}",
        flush=True,
    )

    daily_rows = []
    for si, s in enumerate(sel, 1):
        day = s["date_eastern"]
        tick = np.load(args.ticks / s["file"])
        t_ts = np.ascontiguousarray(tick["ts_100ns"], dtype=np.int64)
        t_px = np.ascontiguousarray(tick["last"], dtype=np.int32)
        t_vol = np.ascontiguousarray(tick["volume"], dtype=np.int64)

        bar = np.load(args.ohlc / ohlc_by_day[day]["file"])
        b_ts = np.asarray(bar["ts_100ns"], dtype=np.int64)
        b_o = np.asarray(bar["open"], dtype=np.int32)
        b_h = np.asarray(bar["high"], dtype=np.int32)
        b_l = np.asarray(bar["low"], dtype=np.int32)
        b_c = np.asarray(bar["close"], dtype=np.int32)
        b_v = np.asarray(bar["volume"], dtype=np.int64)

        ohlc_ts, ohlc_px, ohlc_vol = expand_ohlc_path(b_ts, b_o, b_h, b_l, b_c, b_v)
        close_ts, close_px, close_vol = close_only_arrays(b_ts, b_c, b_v)

        series = {
            "tick": (t_ts, t_px, t_vol),
            "ohlc_hl": (ohlc_ts, ohlc_px, ohlc_vol),
            "close_only": (close_ts, close_px, close_vol),
        }

        for v in VARIANTS:
            for arm, (st, px, vol) in series.items():
                try:
                    r = run_series(st, px, vol, day, v, model, instrument, tick_cents)
                except ValueError as exc:
                    print(f"[{si}/{len(sel)}] {day} {arm} skip ({exc})", flush=True)
                    continue
                daily_rows.append({
                    "date": day,
                    "variant": v.name,
                    "arm": arm,
                    "trades": r["trades"],
                    "net_dollars": r["net_dollars"],
                    "wins": r["wins"],
                })

        if si % 5 == 0 or si == len(sel):
            print(f"[{si}/{len(sel)}] {day}", flush=True)

    daily_path = args.out / "daily.csv"
    with daily_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["date", "variant", "arm", "trades", "net_dollars", "wins"],
        )
        w.writeheader()
        w.writerows(daily_rows)

    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in daily_rows:
        by_key[(r["variant"], r["arm"])].append(r)

    variants = [v.name for v in VARIANTS]
    arms = ["tick", "ohlc_hl", "close_only"]
    summary_rows = []
    for variant in variants:
        for arm in arms:
            s = summarize(by_key[(variant, arm)])
            summary_rows.append({"variant": variant, "arm": arm, **s})

    summary_path = args.out / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "variant", "arm", "days", "trades",
                "net_dollars", "win_rate", "expectancy",
            ],
        )
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n=== summary ({args.fill} fill) ===")
    print(
        f"{'variant':<26}{'arm':<12}{'trades':>8}{'net$':>12}"
        f"{'WR':>8}{'exp$':>8}"
    )
    for r in summary_rows:
        print(
            f"{r['variant']:<26}{r['arm']:<12}{int(r['trades']):>8}"
            f"{r['net_dollars']:>12,.0f}{r['win_rate']*100:>7.1f}%"
            f"{r['expectancy']:>8.1f}"
        )

    print("\n=== delta vs tick ===")
    print(
        f"{'variant':<26}{'arm':<12}{'d_trades':>10}{'d_net$':>12}"
        f"{'d_net%':>9}"
    )
    summary_map = {(r["variant"], r["arm"]): r for r in summary_rows}
    for variant in variants:
        base = summary_map[(variant, "tick")]
        for arm in ["ohlc_hl", "close_only"]:
            r = summary_map[(variant, arm)]
            d_tr = int(r["trades"] - base["trades"])
            d_net = r["net_dollars"] - base["net_dollars"]
            pct = (
                d_net / abs(base["net_dollars"]) * 100.0
                if base["net_dollars"] else 0.0
            )
            print(
                f"{variant:<26}{arm:<12}{d_tr:>+10}"
                f"{d_net:>+12,.0f}{pct:>+8.1f}%"
            )

    fav = "TP1_40_be_tp1_push25pt"
    print(f"\n=== daily PnL correlation vs tick ({fav}) ===")
    by_arm_day: dict[str, dict[str, float]] = defaultdict(dict)
    for r in daily_rows:
        if r["variant"] == fav:
            by_arm_day[r["arm"]][r["date"]] = float(r["net_dollars"])
    tick_days = by_arm_day.get("tick", {})
    for arm in ["ohlc_hl", "close_only"]:
        other = by_arm_day.get(arm, {})
        dates = sorted(set(tick_days) & set(other))
        if len(dates) < 2:
            print(f"{arm}: insufficient days")
            continue
        a = np.array([tick_days[d] for d in dates], dtype=np.float64)
        b = np.array([other[d] for d in dates], dtype=np.float64)
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
        mae = float(np.mean(np.abs(a - b)))
        same = float(np.mean((np.sign(a) == np.sign(b)) | ((a == 0) & (b == 0))))
        print(
            f"{arm}: corr={corr:.3f}  MAE=${mae:.1f}  "
            f"same_sign_day={same*100:.0f}%"
        )

    print(f"\nwrote {summary_path} and {daily_path}")


if __name__ == "__main__":
    main()
