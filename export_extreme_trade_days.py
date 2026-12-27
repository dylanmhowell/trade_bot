"""Export best/worst days with TradingView-style trade geometry for the frontend."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from instruments import get_instrument, price_window
from run_mnq_tick_all_staleva import OUT as SWEEP_OUT, VARIANT, collect_sessions
from sweep import (
    COMMISSION_CENTS,
    EASTERN,
    ENTRY_END,
    LEG_P0,
    LEG_R0,
    LEG_T0,
    MAX_LOTS,
    NET_COL,
    RTH_END,
    STAT0,
    TICK_CENTS,
    clock,
    _eastern_stamp_fields,
    from_100ns,
    rth_profile_for_session,
    session_mean_atr_ticks,
    simulate,
    timestamp_100ns,
)

FRONTEND_JSON = Path("frontend/public/extreme-trade-days.json")


def require_daily(sweep_out: Path):
    path = sweep_out / "daily.csv"
    if not path.exists() or not (sweep_out / "summary.json").exists():
        raise SystemExit(
            f"Missing sweep results in {sweep_out}. "
            "Run run_mnq_tick_all_staleva.py first."
        )
    return path


def pick_extremes(daily_path, n=3):
    rows = list(csv.DictReader(daily_path.open(encoding="utf-8")))
    traded = [r for r in rows if int(r["trades"]) > 0]
    traded.sort(key=lambda r: float(r["net"]))
    worst = traded[:n]
    best = list(reversed(traded[-n:]))
    return best, worst


def build_bars(stamps, prices, poc, vah, val, step_min=1):
    """RTH bars with developing VA sampled on each bar close."""
    _, minutes, rth = _eastern_stamp_fields(stamps)
    idx = np.flatnonzero(rth)
    if len(idx) == 0:
        return []
    px = prices[idx]
    buckets = (minutes[idx] // step_min) * step_min
    starts = np.flatnonzero(np.r_[True, buckets[1:] != buckets[:-1]])
    ends = np.r_[starts[1:] - 1, len(idx) - 1]
    highs = np.maximum.reduceat(px, starts)
    lows = np.minimum.reduceat(px, starts)
    bars = []
    for a, b, high, low in zip(starts, ends, highs, lows):
        last = idx[b]
        minute = int(buckets[a])
        bars.append({
            "t": f"{minute // 60:02d}:{minute % 60:02d}",
            "o": float(px[a]) * 0.25,
            "h": float(high) * 0.25,
            "l": float(low) * 0.25,
            "c": float(px[b]) * 0.25,
            "poc": float(poc[last]) * 0.25,
            "vah": float(vah[last]) * 0.25,
            "val": float(val[last]) * 0.25,
        })
    return bars


def reason_name(code, exit_px, stop0, tp1, opp):
    code = int(code)
    if code == 0:
        return "tp1"
    if code == 1:
        return "poc"
    if code == 3:
        return "fixed"
    if code == 4:
        return "eod"
    if code == 5:
        return "session_close"
    if code == 2:
        # ambiguous: stop vs opp-VA target
        if abs(exit_px - opp) <= abs(exit_px - stop0):
            if abs(exit_px - opp) <= 2:  # within 0.5 pt
                return "opp"
        return "stop"
    return f"code_{code}"


def decode_trades(trades, atr_ticks_used):
    out = []
    for ti, t in enumerate(trades):
        entry_ts = int(t[0])
        entry = int(t[1])
        direction = int(t[2])
        bpoc, bvah, bval = int(t[STAT0]), int(t[STAT0 + 1]), int(t[STAT0 + 2])
        net = int(t[NET_COL]) / 100.0
        # planned levels
        stop0 = entry - direction * VARIANT.stop_ticks
        # reconstruct TP1 from ATR lookback used that day
        raw = int(round(atr_ticks_used * float(VARIANT.atr_mult)))
        raw = max(60, min(int(VARIANT.tp1_max_ticks), raw))
        tp1 = entry + direction * raw
        opp = bval if direction == -1 else bvah
        if VARIANT.opp_pull_ticks:
            opp = opp - direction * int(VARIANT.opp_pull_ticks)

        et = from_100ns(entry_ts).astimezone(EASTERN)
        legs = []
        last_exit_ts = entry_ts
        tp1_hit = False
        for k in range(MAX_LOTS):
            xt = int(t[LEG_T0 + k])
            if xt < 0:
                continue
            xp = int(t[LEG_P0 + k])
            xr = int(t[LEG_R0 + k])
            last_exit_ts = max(last_exit_ts, xt)
            label = reason_name(xr, xp, stop0, tp1, opp)
            if label == "tp1":
                tp1_hit = True
            xt_et = from_100ns(xt).astimezone(EASTERN)
            legs.append({
                "leg": k,
                "exit_et": xt_et.strftime("%H:%M:%S"),
                "exit_t": xt_et.strftime("%H:%M"),
                "exit_px": xp * 0.25,
                "reason": label,
            })
        # after TP1, BE moves stop to entry — note effective stop for display
        stop_final = entry if tp1_hit and VARIANT.move_be else stop0
        out.append({
            "id": ti,
            "dir": "long" if direction > 0 else "short",
            "entry_et": et.strftime("%H:%M:%S"),
            "entry_t": et.strftime("%H:%M"),
            "entry": entry * 0.25,
            "net": round(net, 2),
            "stop0": stop0 * 0.25,
            "stop_final": stop_final * 0.25,
            "tp1": tp1 * 0.25,
            "opp": opp * 0.25,
            "poc": bpoc * 0.25,
            "vah": bvah * 0.25,
            "val": bval * 0.25,
            "tp1_ticks": raw,
            "exit_t": from_100ns(last_exit_ts).astimezone(EASTERN).strftime("%H:%M"),
            "legs": legs,
            "tp1_hit": tp1_hit,
        })
    return out


def simulate_day(session, atr_history):
    day = session["date_eastern"]
    data = np.load(session["file"])
    prices = np.ascontiguousarray(data["last"], dtype=np.int32)
    stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
    sizes = np.ascontiguousarray(data["volume"], dtype=np.int64)
    inst = get_instrument("mnq")
    base, size = int(inst["default_base"]), int(inst["default_size"])
    lo_px, hi_px = int(prices.min()), int(prices.max())
    if lo_px < base or hi_px >= base + size:
        base, size = price_window(lo_px, hi_px)

    day_ids, minutes, rth_mask = _eastern_stamp_fields(stamps)
    date = datetime.fromisoformat(day).date()
    es = timestamp_100ns(datetime.combine(date, clock(VARIANT.entry_hour, VARIANT.entry_minute), tzinfo=EASTERN))
    ee = timestamp_100ns(datetime.combine(date, ENTRY_END, tzinfo=EASTERN))
    fl = timestamp_100ns(datetime.combine(date, RTH_END, tzinfo=EASTERN))
    poc, vah, val = rth_profile_for_session(prices, sizes, stamps, base=base, size=size, rth_mask=rth_mask)

    entry_ok = np.ones(len(prices), dtype=np.int8)
    if date.weekday() == 4:
        entry_ok[:] = 0
    lookback_n = VARIANT.atr_lookback_days
    if len(atr_history) < lookback_n:
        entry_ok[:] = 0
        atr = np.zeros(len(prices), dtype=np.int32)
        atr_used = 0
    else:
        atr_used = int(round(float(np.mean(atr_history[-lookback_n:]))))
        atr = np.full(len(prices), atr_used, dtype=np.int32)

    trades, _ = simulate(
        stamps, prices, poc, vah, val, day_ids,
        es, ee, fl, 0,
        VARIANT.stop_ticks, VARIANT.lots, VARIANT.tp1_ticks,
        VARIANT.use_poc_rung, VARIANT.use_opp_rung, VARIANT.runner_ticks,
        VARIANT.min_poc_dist, VARIANT.move_be, VARIANT.trail_ticks,
        atr, float(VARIANT.atr_mult), 60, int(VARIANT.tp1_max_ticks),
        0, 0, 1, entry_ok,
        int(VARIANT.opp_pull_ticks or 0), 0,
        TICK_CENTS, COMMISSION_CENTS,
    )
    bars = build_bars(stamps, prices, poc, vah, val, step_min=1)
    decoded = decode_trades(trades, atr_used)
    day_atr = float(session_mean_atr_ticks(prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth_mask))
    return {
        "date": day,
        "dataset": session["root"],
        "atr_lookback_ticks": atr_used,
        "tp1_ticks": max(60, min(400, int(round(atr_used * 0.75)))) if atr_used else None,
        "net": round(sum(t["net"] for t in decoded), 2),
        "trades": decoded,
        "bars": bars,
    }, day_atr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", type=Path, default=SWEEP_OUT,
                    help="output directory from run_mnq_tick_all_staleva.py")
    ap.add_argument("--sessions", nargs="+", type=Path,
                    help="MNQ session directories (default: those recorded by the sweep)")
    ap.add_argument("--out", type=Path, default=FRONTEND_JSON)
    args = ap.parse_args()

    daily_path = require_daily(args.sweep)
    summary = json.loads((args.sweep / "summary.json").read_text(encoding="utf-8"))
    best, worst = pick_extremes(daily_path, 3)
    print("BEST:", [(r["date"], r["net"]) for r in best])
    print("WORST:", [(r["date"], r["net"]) for r in worst])

    wanted = {r["date"] for r in best + worst}
    roots = args.sessions
    if roots is None and summary.get("sessions"):
        roots = [Path(p) for p in summary["sessions"]]
    sessions = collect_sessions(roots)
    missing = wanted - {s["date_eastern"] for s in sessions}
    if missing:
        raise SystemExit(f"Sessions missing for chart days: {', '.join(sorted(missing))}")

    # rebuild atr history chronologically
    atr_history = []
    payloads = {}
    for s in sessions:
        if len(payloads) == len(wanted):
            break
        day = s["date_eastern"]
        if day in wanted:
            detail, day_atr = simulate_day(s, atr_history)
            payloads[day] = detail
            print(f"exported {day} net=${detail['net']:+.1f} trades={len(detail['trades'])} bars={len(detail['bars'])}", flush=True)
        else:
            data = np.load(s["file"])
            prices = np.ascontiguousarray(data["last"], dtype=np.int32)
            stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
            day_atr = float(session_mean_atr_ticks(prices, stamps))
        if day_atr > 0:
            atr_history.append(day_atr)

    def pack(rows, kind):
        out = []
        for i, r in enumerate(rows, 1):
            d = payloads[r["date"]]
            d = {**d, "rank": i, "kind": kind, "day_net_csv": float(r["net"])}
            out.append(d)
        return out

    doc = {
        "variant": VARIANT.name,
        "rule": "stale outside-VA disarm",
        "sweep": {k: v for k, v in summary.items() if k != "sessions"},
        "best": pack(best, "best"),
        "worst": pack(worst, "worst"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc), encoding="utf-8")
    (args.sweep / "extreme-trade-days.json").write_text(json.dumps(doc), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

