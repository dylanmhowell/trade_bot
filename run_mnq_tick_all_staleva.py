"""Run ATR5×0.75 BE+push25+nofri across all MNQ tick datasets (chronological)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from instruments import get_instrument, price_window
from sweep import (
    COMMISSION_CENTS,
    EASTERN,
    ENTRY_END,
    NET_COL,
    RTH_END,
    TICK_CENTS,
    Variant,
    _eastern_stamp_fields,
    clock,
    rth_profile_for_session,
    session_mean_atr_ticks,
    simulate,
    timestamp_100ns,
)


def default_roots() -> list[Path]:
    roots = []
    for root in sorted(Path("output/datasets").glob("tick_*")):
        manifest = root / "manifest.json"
        if root.name.startswith("tick_mes_") or not manifest.exists():
            continue
        man = json.loads(manifest.read_text(encoding="utf-8"))
        instrument = str(man.get("instrument") or "mnq").lower()
        if instrument.startswith("mnq"):
            roots.append(root)
    return roots


OUT = Path("output/sweep_mnq_tick_all_staleva")
VARIANT = Variant(
    name="ATR5_x0p75_be_push25_nofri",
    stop_ticks=240,
    lots=2,
    tp1_ticks=160,
    use_poc_rung=False,
    use_opp_rung=True,
    runner_ticks=0,
    atr_mult=0.75,
    atr_lookback_days=5,
    tp1_max_ticks=400,
    move_be=True,
    opp_pull_ticks=-100,
    no_friday=True,
    family="atr5",
)


def collect_sessions(roots: list[Path] | None = None):
    by_day = {}
    if roots is None:
        roots = default_roots()
    for root in roots:
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for s in man["sessions"]:
            if not s.get("include_in_primary", True):
                continue
            day = s["date_eastern"]
            # Prefer longer / later dataset on overlap (oct26 overlap)
            rec = {
                "date_eastern": day,
                "file": root / s["file"],
                "root": root.name,
                "base": man.get("base"),
                "size": man.get("size"),
                "tick_cents": man.get("tick_cents"),
            }
            if day not in by_day:
                by_day[day] = rec
            else:
                # keep existing unless new root is the later oct window replacing
                if "10-26" in root.name and "10-01" in by_day[day]["root"]:
                    by_day[day] = rec
    return [by_day[d] for d in sorted(by_day)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sessions", nargs="+", type=Path,
        help="MNQ session directories (default: MNQ tick datasets under output/datasets)",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, help="run only the first N chronological sessions")
    args = ap.parse_args()
    out = args.out
    roots = args.sessions if args.sessions is not None else default_roots()
    sel = collect_sessions(roots)
    if args.limit is not None:
        sel = sel[:args.limit]
    if not sel:
        ap.error("no primary sessions found")
    out.mkdir(parents=True, exist_ok=True)
    inst = get_instrument("mnq")
    tick_cents = int(TICK_CENTS)
    hist_base = int(inst["default_base"])
    hist_size = int(inst["default_size"])

    print(f"days={len(sel)} variant={VARIANT.name}", flush=True)
    for s in sel[:3]:
        print(f"  first {s['date_eastern']} {s['root']}", flush=True)
    print(f"  ... last {sel[-1]['date_eastern']} {sel[-1]['root']}", flush=True)

    atr_history = []
    daily = []
    equity = 0.0
    equity_curve = []
    trades_all = 0
    t0 = time.perf_counter()

    for si, s in enumerate(sel, 1):
        day = s["date_eastern"]
        data = np.load(s["file"])
        prices = np.ascontiguousarray(data["last"], dtype=np.int32)
        stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
        sizes = np.ascontiguousarray(data["volume"], dtype=np.int64)
        lo_px, hi_px = int(prices.min()), int(prices.max())
        base, size = hist_base, hist_size
        if lo_px < base or hi_px >= base + size:
            base, size = price_window(lo_px, hi_px)

        day_ids, minutes, rth_mask = _eastern_stamp_fields(stamps)
        date = datetime.fromisoformat(day).date()
        es = timestamp_100ns(
            datetime.combine(date, clock(VARIANT.entry_hour, VARIANT.entry_minute), tzinfo=EASTERN)
        )
        ee = timestamp_100ns(datetime.combine(date, ENTRY_END, tzinfo=EASTERN))
        fl = timestamp_100ns(datetime.combine(date, RTH_END, tzinfo=EASTERN))

        try:
            poc, vah, val = rth_profile_for_session(
                prices, sizes, stamps, base=base, size=size, rth_mask=rth_mask
            )
        except ValueError as exc:
            print(f"[{si}/{len(sel)}] {day} skip ({exc})", flush=True)
            continue

        day_atr = session_mean_atr_ticks(
            prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth_mask
        )
        entry_ok = np.ones(len(prices), dtype=np.int8)
        if date.weekday() == 4:
            entry_ok[:] = 0

        lookback_n = VARIANT.atr_lookback_days
        if len(atr_history) < lookback_n:
            entry_ok[:] = 0
            atr = np.zeros(len(prices), dtype=np.int32)
            warm = False
        else:
            look = int(round(float(np.mean(atr_history[-lookback_n:]))))
            atr = np.full(len(prices), look, dtype=np.int32)
            warm = True

        trades, summary = simulate(
            stamps, prices, poc, vah, val, day_ids,
            es, ee, fl, 0,
            VARIANT.stop_ticks, VARIANT.lots, VARIANT.tp1_ticks,
            VARIANT.use_poc_rung, VARIANT.use_opp_rung, VARIANT.runner_ticks,
            VARIANT.min_poc_dist, VARIANT.move_be, VARIANT.trail_ticks,
            atr, float(VARIANT.atr_mult), 60, int(VARIANT.tp1_max_ticks),
            0, 0, 1, entry_ok,
            int(VARIANT.opp_pull_ticks or 0), 0,
            tick_cents, COMMISSION_CENTS,
        )
        nets = [int(t[NET_COL]) / 100.0 for t in trades]
        day_net = float(sum(nets))
        n_tr = len(nets)
        equity += day_net
        trades_all += n_tr
        daily.append({
            "date": day,
            "dataset": s["root"],
            "warm": int(warm),
            "trades": n_tr,
            "net": round(day_net, 2),
            "equity": round(equity, 2),
            "wins": sum(1 for x in nets if x > 0),
        })
        equity_curve.append({"date": day, "equity": round(equity, 2), "net": round(day_net, 2)})
        if day_atr > 0:
            atr_history.append(float(day_atr))

        if si % 10 == 0 or si == len(sel):
            print(
                f"[{si}/{len(sel)}] {day} trades={n_tr} day=${day_net:+.0f} eq=${equity:+.0f}",
                flush=True,
            )

    if not daily:
        raise SystemExit("No sessions with RTH ticks found.")

    # period rollups
    periods = {}
    for row in daily:
        p = row["dataset"]
        periods.setdefault(p, {"trades": 0, "net": 0.0, "days": 0, "wins": 0})
        periods[p]["trades"] += row["trades"]
        periods[p]["net"] += row["net"]
        periods[p]["days"] += 1
        periods[p]["wins"] += row["wins"]

    summary = {
        "variant": VARIANT.name,
        "sessions": [str(p) for p in roots],
        "rule": "disarm on stale outside-VA (no reclaim retest)",
        "days": len(daily),
        "trades": trades_all,
        "net": round(equity, 2),
        "win_rate": (
            sum(r["wins"] for r in daily) / trades_all if trades_all else 0.0
        ),
        "max_dd": None,
        "periods": {
            k: {
                **v,
                "net": round(v["net"], 2),
                "win_rate": (v["wins"] / v["trades"]) if v["trades"] else 0.0,
            }
            for k, v in periods.items()
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    # max DD from equity curve
    peak = 0.0
    max_dd = 0.0
    for pt in equity_curve:
        peak = max(peak, pt["equity"])
        max_dd = max(max_dd, peak - pt["equity"])
    summary["max_dd"] = round(max_dd, 2)

    with (out / "daily.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(daily[0].keys()))
        w.writeheader()
        w.writerows(daily)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "equity.json").write_text(json.dumps(equity_curve, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
