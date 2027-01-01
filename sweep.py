"""Run variants across all primary sessions and print a comparison."""

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, time as clock, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from numba import njit

from instruments import champion_params, get_instrument


EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# Default quarter-point histogram window (overridden per dataset/session).
BASE = 60_000
SIZE = 100_000
MAX_TRADES = 5_000
MAX_LOTS = 8  # allow up to 4× size scale (base 2 lots)

TICK_CENTS = 50
COMMISSION_CENTS = 50
STOP_SLIP_TICKS = 1
MIN_RUNG_GAP_TICKS = 20

RTH_START = clock(9, 30)
RTH_END = clock(16, 0)
ENTRY_START = clock(10, 15)
ENTRY_END = clock(15, 0)

COOLDOWN_100NS = 15 * 60 * 10_000_000
MAX_DAILY_TRADES = 5
MIN_POC_DISTANCE_TICKS = 120

RUNG_TP1, RUNG_POC, RUNG_OPP, RUNG_FIXED = 0, 1, 2, 3

REASONS = {
    0: "tp1", 1: "poc_rung", 2: "opp_rung",
    3: "fixed_runner", 4: "session_end", 5: "session_close",
}

# Prop firm thresholds
PROP_DD_LIMIT_CENTS = 200_000   # $2,000 EOD trailing drawdown limit
PROP_TARGET_CENTS = 300_000     # $3,000 profit target

# Trade-row column layout, shared by simulate() and the reporting code.
LEG_T0 = 3
LEG_P0 = LEG_T0 + MAX_LOTS
LEG_R0 = LEG_P0 + MAX_LOTS
STAT0 = LEG_R0 + MAX_LOTS
NET_COL = STAT0 + 5


@dataclass(frozen=True)
class Variant:
    name: str
    stop_ticks: int
    lots: int
    tp1_ticks: int
    use_poc_rung: bool
    use_opp_rung: bool
    runner_ticks: int
    min_poc_dist: int = MIN_POC_DISTANCE_TICKS
    move_be: bool = False
    trail_ticks: int = 0        # 0 = off; activates after TP1 fills
    entry_hour: int = 10
    entry_minute: int = 15
    atr_mult: float = 0.0       # >0 → TP1 = clamp(ATR15 * mult) in ticks
    tp2_ticks: int = 0          # offset beyond TP1 for lot 2 (3-lot family)
    tp2_at_poc: bool = False    # lot 2 targets developing POC instead
    tp1_lots: int = 1           # how many lots share the TP1 price (rest → runner)
    # Block new entries when price is outside session VWAP ± sigma*stdev
    # (trend/impulse filter). persist_secs=0 → check at signal only;
    # >0 → must have been outside continuously for that long.
    vwap_sigma: float = 0.0
    vwap_persist_secs: int = 0
    # Offset opp-VA runner vs the far edge at entry (ticks).
    # Positive = toward entry (pull in); negative = beyond VA (push out).
    opp_pull_ticks: int = 0
    # Move surviving stops to entry once price reaches the entry-time POC
    # in the trade's favor (distinct from move_be, which fires on TP1 fill).
    be_on_poc: bool = False
    no_friday: bool = False
    # When >0 with atr_mult: TP1 = clamp(mean(prior N days' ATR) * atr_mult)
    # instead of developing intraday ATR.
    atr_lookback_days: int = 0
    tp1_max_ticks: int = 0      # 0 → use module TP1_MAX_TICKS
    family: str = "legacy"
    note: str = ""


def _k60(**kw):
    """K_two_lot_60 base: 2 lots, opp-VA runner, 60pt stop."""
    base = dict(
        stop_ticks=240, lots=2, tp1_ticks=80,
        use_poc_rung=False, use_opp_rung=True, runner_ticks=0,
    )
    base.update(kw)
    return Variant(**base)


LEGACY_VARIANTS = [
    Variant("A_control", stop_ticks=120, lots=2, tp1_ticks=80,
            use_poc_rung=False, use_opp_rung=True, runner_ticks=320,
            family="legacy",
            note="baseline control, no breakeven, 10:15 entry"),
    Variant("O_be_30", stop_ticks=120, lots=2, tp1_ticks=80,
            use_poc_rung=False, use_opp_rung=True, runner_ticks=320,
            move_be=True, family="legacy", note="A + breakeven after TP1"),
    Variant("P_late_30", stop_ticks=120, lots=2, tp1_ticks=80,
            use_poc_rung=False, use_opp_rung=True, runner_ticks=320,
            entry_hour=11, entry_minute=0, family="legacy",
            note="A + 11:00 entry floor"),
    Variant("Q_be_late_30", stop_ticks=120, lots=2, tp1_ticks=80,
            use_poc_rung=False, use_opp_rung=True, runner_ticks=320,
            move_be=True, entry_hour=11, entry_minute=0, family="legacy",
            note="A + breakeven + 11:00 floor"),
    _k60(name="K_two_lot_60", family="legacy",
         note="2 lots: TP1 20pt banked, 1 lot to opp VA edge, 60pt stop"),
    _k60(name="R_be_60", move_be=True, family="legacy",
         note="K + breakeven after TP1"),
    _k60(name="S_be_late_60", move_be=True, entry_hour=11, entry_minute=0,
         family="legacy", note="K + breakeven + 11:00 floor"),
    _k60(name="T_trail20_60", trail_ticks=80, family="legacy",
         note="K + 20pt trail after TP1 (locks BE at TP1)"),
    _k60(name="U_trail30_60", trail_ticks=120, family="legacy",
         note="K + 30pt trail after TP1 (tightens to -10pt at TP1)"),
    _k60(name="V_be_trail30_60", move_be=True, trail_ticks=120, family="legacy",
         note="K + BE at TP1, then 30pt trail once > +30pt"),
    _k60(name="W_be_trail40_60", move_be=True, trail_ticks=160, family="legacy",
         note="K + BE at TP1, then 40pt trail once > +40pt"),
]

# Static TP1 plateau on K base (points → ticks = pts * 4)
STATIC_TP1_VARIANTS = [
    _k60(name="K_two_lot_60", family="static_tp1",
         note="control: TP1 20pt"),
] + [
    _k60(name=f"TP1_{pts}pt", tp1_ticks=pts * 4, family="static_tp1",
         note=f"K base, static TP1 {pts}pt")
    for pts in (15, 20, 25, 30, 35, 40, 45, 50)
]

# ATR(14) on 15-minute RTH bars → TP1 = clamp(k * ATR, 15..50 pt)
ATR_TP1_VARIANTS = [
    _k60(name="K_two_lot_60", family="atr_tp1",
         note="control: fixed TP1 20pt"),
] + [
    _k60(name=f"ATR15_x{str(k).replace('.', 'p')}", atr_mult=float(k),
         family="atr_tp1",
         note=f"TP1 = clamp({k}×ATR(14,15m), 15–50pt); skip entry until ATR warm")
    for k in (0.5, 0.75, 1.0, 1.25, 1.5)
]

# 3 MNQ: TP1=20, TP2 = offset past TP1 or POC, TP3 = opp VA
THREE_LOT_VARIANTS = [
    _k60(name="K_two_lot_60", family="three_lot",
         note="2-lot control for comparison"),
] + [
    _k60(name=f"L3_tp2_{pts}pt", lots=3, tp1_ticks=80, tp2_ticks=pts * 4,
         family="three_lot",
         note=f"3 lots: TP1 20pt, TP2 +{pts}pt past TP1, TP3 opp VA")
    for pts in (10, 15, 20, 25, 30)
] + [
    _k60(name="L3_tp2_poc", lots=3, tp1_ticks=80, tp2_at_poc=True,
         family="three_lot",
         note="3 lots: TP1 20pt, TP2 at POC, TP3 opp VA"),
]

# Scale-out: N lots at TP1, 1 runner to opp VA
SCALE_OUT_VARIANTS = [
    _k60(name="TP1_40pt", tp1_ticks=160, family="scale_out",
         note="2-lot control: 1×40pt + opp VA"),
    _k60(name="L3_2x40_opp", lots=3, tp1_ticks=160, tp1_lots=2,
         family="scale_out",
         note="3 lots: 2 off at 40pt, 1 to opp VA"),
    _k60(name="L3_2x20_opp", lots=3, tp1_ticks=80, tp1_lots=2,
         family="scale_out",
         note="3 lots: 2 off at 20pt, 1 to opp VA"),
    _k60(name="L3_2x45_opp", lots=3, tp1_ticks=180, tp1_lots=2,
         family="scale_out",
         note="3 lots: 2 off at 45pt, 1 to opp VA"),
]

# VWAP ± 2σ impulse filter on the 40pt plateau candidate
VWAP_FILTER_VARIANTS = [
    _k60(name="TP1_40pt", tp1_ticks=160, family="vwap_filter",
         note="control: TP1 40pt, no VWAP filter"),
    _k60(name="TP1_40_vwap2", tp1_ticks=160, vwap_sigma=2.0,
         family="vwap_filter",
         note="TP1 40pt; block entry if price outside VWAP±2σ at signal"),
    _k60(name="TP1_40_vwap2_5m", tp1_ticks=160, vwap_sigma=2.0,
         vwap_persist_secs=300, family="vwap_filter",
         note="TP1 40pt; block while outside VWAP±2σ for ≥5 minutes"),
    _k60(name="TP1_40_vwap2_15m", tp1_ticks=160, vwap_sigma=2.0,
         vwap_persist_secs=900, family="vwap_filter",
         note="TP1 40pt; block while outside VWAP±2σ for ≥15 minutes"),
]

# Opp-VA runner pulled toward entry (stalls just short of far edge)
RUNNER_PULL_VARIANTS = [
    _k60(name="TP1_40pt", tp1_ticks=160, family="runner_pull",
         note="control: TP1 40pt, opp VA exact"),
] + [
    _k60(
        name=f"TP1_40_pull{pts}pt",
        tp1_ticks=160,
        opp_pull_ticks=pts * 4,
        family="runner_pull",
        note=f"TP1 40pt; opp VA {pts}pt closer to entry than at signal",
    )
    for pts in (5, 10, 15, 20, 25)
]

# Opp-VA runner pushed beyond the far edge (same offsets the other way)
RUNNER_PUSH_VARIANTS = [
    _k60(name="TP1_40pt", tp1_ticks=160, family="runner_push",
         note="control: TP1 40pt, opp VA exact"),
] + [
    _k60(
        name=f"TP1_40_push{pts}pt",
        tp1_ticks=160,
        opp_pull_ticks=-(pts * 4),
        family="runner_push",
        note=f"TP1 40pt; opp VA {pts}pt beyond far edge at signal",
    )
    for pts in (5, 10, 15, 20, 25)
]

# Breakeven triggers on production 40pt base
BE_POC_VARIANTS = [
    _k60(name="TP1_40pt", tp1_ticks=160, family="be_poc",
         note="control: TP1 40pt, no breakeven"),
    _k60(name="TP1_40_be_tp1", tp1_ticks=160, move_be=True, family="be_poc",
         note="BE after TP1 fill (already tested on K/20pt)"),
    _k60(name="TP1_40_be_poc", tp1_ticks=160, be_on_poc=True, family="be_poc",
         note="BE once price reaches entry-time POC"),
    _k60(name="TP1_40_be_poc_tp1", tp1_ticks=160, move_be=True,
         be_on_poc=True, family="be_poc",
         note="BE on POC reach or TP1 fill, whichever first"),
]

# Shortlist for OOS / holdout checks (production candidates)
CHAMPION_VARIANTS = [
    _k60(name="K_two_lot_60", family="champion",
         note="original TP1 20pt + opp VA, 60pt stop"),
    _k60(name="TP1_40pt", tp1_ticks=160, family="champion",
         note="production TP1 40pt, no BE"),
    _k60(name="TP1_40_be_tp1", tp1_ticks=160, move_be=True, family="champion",
         note="40pt + BE after TP1"),
    _k60(name="TP1_40_be_tp1_push25pt", tp1_ticks=160, move_be=True,
         opp_pull_ticks=-100, family="champion",
         note="40pt + BE@TP1 + opp VA +25pt (primary favorite)"),
]

# Same champions with no Friday entries
CHAMPION_NOFRI_VARIANTS = [
    _k60(name=f"{v.name}_nofri", tp1_ticks=v.tp1_ticks, move_be=v.move_be,
         opp_pull_ticks=v.opp_pull_ticks, no_friday=True, family="champion_nofri",
         note=f"{v.note}; no Friday entries")
    for v in CHAMPION_VARIANTS
]

# TP1 = 0.75 × mean(prior 5 trading days' RTH ATR); optional BE/push/nofri
ATR5_VARIANTS = [
    _k60(name="ATR5_x0p75", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, family="atr5",
         note="TP1=0.75×mean ATR(prior 5 days); clamp 15–100pt"),
    _k60(name="ATR5_x0p75_be", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, move_be=True, family="atr5",
         note="ATR5×0.75 + BE after TP1"),
    _k60(name="ATR5_x0p75_be_push25", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, move_be=True, opp_pull_ticks=-100, family="atr5",
         note="ATR5×0.75 + BE@TP1 + opp VA +25pt"),
    _k60(name="ATR5_x0p75_nofri", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, no_friday=True, family="atr5",
         note="ATR5×0.75; no Friday entries"),
    _k60(name="ATR5_x0p75_be_nofri", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, move_be=True, no_friday=True, family="atr5",
         note="ATR5×0.75 + BE; no Friday"),
    _k60(name="ATR5_x0p75_be_push25_nofri", atr_mult=0.75, atr_lookback_days=5,
         tp1_max_ticks=400, move_be=True, opp_pull_ticks=-100, no_friday=True,
         family="atr5",
         note="ATR5×0.75 + BE + push25; no Friday"),
]


def live_champion_variants(instrument: str = "mnq") -> list[Variant]:
    """Dollar-matched production champion for MNQ or MES."""
    p = champion_params(instrument)
    label = instrument.upper()
    return [
        _k60(
            name=f"{label}_ATR5_be_push_nofri",
            stop_ticks=p["stop_ticks"],
            tp1_ticks=p["tp1_ticks"],
            min_poc_dist=p["min_poc_dist"],
            move_be=True,
            opp_pull_ticks=p["opp_pull_ticks"],
            no_friday=True,
            atr_mult=p["atr_mult"],
            atr_lookback_days=p["atr_lookback_days"],
            tp1_max_ticks=p["tp1_max_ticks"],
            family="live_champion",
            note=(
                f"{label} champion: ATR5×0.75 + BE@TP1 + push "
                f"{abs(p['opp_pull_ticks'])/4:.0f}pt + no Friday; "
                f"stop {p['stop_ticks']/4:.0f}pt"
            ),
        ),
    ]


def mes_stop_variants() -> list[Variant]:
    """MES champion stack with tighter stops (VA often cleaner on ES micros)."""
    p = champion_params("mes")
    out = []
    for pts in (5, 10, 15, 24):
        out.append(
            _k60(
                name=f"MES_stop{pts}pt_ATR5_be_push_nofri",
                stop_ticks=pts * 4,
                tp1_ticks=p["tp1_ticks"],
                min_poc_dist=p["min_poc_dist"],
                move_be=True,
                opp_pull_ticks=p["opp_pull_ticks"],
                no_friday=True,
                atr_mult=p["atr_mult"],
                atr_lookback_days=p["atr_lookback_days"],
                tp1_max_ticks=p["tp1_max_ticks"],
                family="mes_stops",
                note=(
                    f"MES stop {pts}pt (${pts * 5}); ATR5×0.75 + BE + push10 + nofri"
                ),
            )
        )
    # 5pt stop, 4 lots (2× size): 2 at TP1, 2 runners to opp VA + push
    out.append(
        _k60(
            name="MES_stop5pt_4lot_ATR5_be_push_nofri",
            stop_ticks=20,
            lots=4,
            tp1_ticks=p["tp1_ticks"],
            tp1_lots=2,
            min_poc_dist=p["min_poc_dist"],
            move_be=True,
            opp_pull_ticks=p["opp_pull_ticks"],
            no_friday=True,
            atr_mult=p["atr_mult"],
            atr_lookback_days=p["atr_lookback_days"],
            tp1_max_ticks=p["tp1_max_ticks"],
            family="mes_stops",
            note="MES stop 5pt ×4 lots (2@TP1 + 2 runners); ATR5 + BE + push10 + nofri",
        )
    )
    # 5pt stop, 6 lots: 3 at TP1, 3 runners
    out.append(
        _k60(
            name="MES_stop5pt_6lot_ATR5_be_push_nofri",
            stop_ticks=20,
            lots=6,
            tp1_ticks=p["tp1_ticks"],
            tp1_lots=3,
            min_poc_dist=p["min_poc_dist"],
            move_be=True,
            opp_pull_ticks=p["opp_pull_ticks"],
            no_friday=True,
            atr_mult=p["atr_mult"],
            atr_lookback_days=p["atr_lookback_days"],
            tp1_max_ticks=p["tp1_max_ticks"],
            family="mes_stops",
            note="MES stop 5pt ×6 lots (3@TP1 + 3 runners); ATR5 + BE + push10 + nofri",
        )
    )
    return out


def mes_push_variants() -> list[Variant]:
    """MES 5pt champion stack; sweep runner push beyond opp VA."""
    p = champion_params("mes")
    out = []
    for pts in (0, 2, 5, 7, 10):
        out.append(
            _k60(
                name=f"MES_stop5pt_push{pts}pt_ATR5_be_nofri",
                stop_ticks=20,
                tp1_ticks=p["tp1_ticks"],
                min_poc_dist=p["min_poc_dist"],
                move_be=True,
                opp_pull_ticks=-(pts * 4),
                no_friday=True,
                atr_mult=p["atr_mult"],
                atr_lookback_days=p["atr_lookback_days"],
                tp1_max_ticks=p["tp1_max_ticks"],
                family="mes_push",
                note=(
                    f"MES stop 5pt + push {pts}pt; ATR5×0.75 + BE + nofri"
                ),
            )
        )
    # Best geometry (push 0) at 2× / 3× size
    for lots, tp1_lots in ((4, 2), (6, 3)):
        out.append(
            _k60(
                name=f"MES_stop5pt_push0_ATR5_be_nofri_{lots}lot",
                stop_ticks=20,
                lots=lots,
                tp1_lots=tp1_lots,
                tp1_ticks=p["tp1_ticks"],
                min_poc_dist=p["min_poc_dist"],
                move_be=True,
                opp_pull_ticks=0,
                no_friday=True,
                atr_mult=p["atr_mult"],
                atr_lookback_days=p["atr_lookback_days"],
                tp1_max_ticks=p["tp1_max_ticks"],
                family="mes_push",
                note=(
                    f"MES stop 5pt + push 0 ×{lots} lots "
                    f"({tp1_lots}@TP1 + {lots - tp1_lots} runner); ATR5 + BE + nofri"
                ),
            )
        )
    return out


# Stack: BE-after-TP1 baseline + runner push beyond opp VA
BE_PUSH_VARIANTS = [
    _k60(name="TP1_40_be_tp1", tp1_ticks=160, move_be=True, family="be_push",
         note="control: TP1 40pt + BE after TP1"),
] + [
    _k60(
        name=f"TP1_40_be_tp1_push{pts}pt",
        tp1_ticks=160,
        move_be=True,
        opp_pull_ticks=-(pts * 4),
        family="be_push",
        note=f"40pt + BE@TP1; opp VA {pts}pt beyond far edge",
    )
    for pts in (15, 20, 25)
] + [
    _k60(name="TP1_50_be_tp1", tp1_ticks=200, move_be=True, family="be_push",
         note="side check: TP1 50pt + BE after TP1"),
    _k60(name="TP1_50_be_tp1_push25pt", tp1_ticks=200, move_be=True,
         opp_pull_ticks=-100, family="be_push",
         note="side check: 50pt + BE@TP1 + opp VA +25pt"),
]

VARIANTS = LEGACY_VARIANTS
TP1_MIN_TICKS = 60    # 15 points
TP1_MAX_TICKS = 200   # 50 points
ATR_LEN = 14
ATR_BAR_MINUTES = 15

FILL_MODELS = ((0, "touch"), (1, "trade_through"))


# ---------------------------------------------------------------- utilities
def timestamp_100ns(instant):
    e = instant.astimezone(UTC) - EPOCH
    return (e.days * 86_400 * 10_000_000
            + e.seconds * 10_000_000
            + e.microseconds * 10)


def from_100ns(value):
    s, f = divmod(int(value), 10_000_000)
    return datetime.fromtimestamp(s, UTC).replace(microsecond=f // 10)


def price_text(ticks):
    return f"{ticks / 4:.2f}"


_EPOCH_ORDINAL = 719163  # date(1970, 1, 1).toordinal()
_NS_PER_DAY = 86_400_000_000_000
_RTH_START_MIN = 9 * 60 + 30
_RTH_END_MIN = 16 * 60


def eastern_day_id(stamp):
    return from_100ns(stamp).astimezone(EASTERN).date().toordinal()


def _eastern_stamp_fields(stamps):
    """Vectorized UTC 100ns -> (day_ordinals int64, minute_of_day int32, rth_mask bool)."""
    import pandas as pd

    n = len(stamps)
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.bool_),
        )
    idx = pd.to_datetime(stamps // 10, unit="us", utc=True).tz_convert(EASTERN)
    day_ids = (
        idx.tz_localize(None)
        .to_numpy()
        .astype("datetime64[D]")
        .astype(np.int64)
        + _EPOCH_ORDINAL
    )
    minutes = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int32)
    rth_mask = (minutes >= _RTH_START_MIN) & (minutes < _RTH_END_MIN)
    return np.ascontiguousarray(day_ids, dtype=np.int64), minutes, rth_mask


@njit(cache=True)
def _vwap_entry_ok_core(prices, sizes, stamps, rth_mask, sigma, persist_ns):
    """Numba core for session VWAP ± sigma filter. rth_mask: 1 during RTH."""
    n = len(prices)
    ok = np.ones(n, np.int8)
    sum_v = 0.0
    sum_pv = 0.0
    sum_p2v = 0.0
    outside_since = np.int64(-1)
    for i in range(n):
        if rth_mask[i] == 0:
            ok[i] = 1
            outside_since = np.int64(-1)
            continue
        px = float(prices[i])
        vol = float(sizes[i]) if sizes[i] > 0 else 1.0
        sum_v += vol
        sum_pv += px * vol
        sum_p2v += px * px * vol
        if sum_v <= 0.0:
            ok[i] = 1
            continue
        vwap = sum_pv / sum_v
        var = sum_p2v / sum_v - vwap * vwap
        if var < 0.0:
            var = 0.0
        std = var ** 0.5
        if std <= 0.0:
            ok[i] = 1
            outside_since = np.int64(-1)
            continue
        outside = abs(px - vwap) > (sigma * std)
        if not outside:
            outside_since = np.int64(-1)
            ok[i] = 1
            continue
        stamp = stamps[i]
        if outside_since < 0:
            outside_since = stamp
        fired = 1 if persist_ns <= 0 else (
            1 if (stamp - outside_since) >= persist_ns else 0
        )
        ok[i] = 0 if fired == 1 else 1
    return ok


def session_vwap_entry_ok(
    prices, sizes, stamps, sigma=2.0, persist_secs=0, *, rth_mask=None
):
    """Allow-entry mask from developing RTH session VWAP ± sigma*stdev.

    Returns int8 array: 1 = may enter, 0 = block (price treated as impulsive /
    trending relative to session VWAP). Variance is volume-weighted.
    persist_secs > 0 requires a continuous outside-band streak at least that long
    (using tick timestamps); 0 means check the signal tick only.
    """
    n = len(prices)
    if n == 0 or sigma <= 0:
        return np.ones(n, dtype=np.int8)

    if rth_mask is None:
        _, _, rth_bool = _eastern_stamp_fields(stamps)
    else:
        rth_bool = rth_mask
    rth_i8 = np.ascontiguousarray(rth_bool, dtype=np.int8)

    persist_ns = int(persist_secs) * 10_000_000
    return _vwap_entry_ok_core(
        np.ascontiguousarray(prices, dtype=np.int32),
        np.ascontiguousarray(sizes, dtype=np.int64),
        np.ascontiguousarray(stamps, dtype=np.int64),
        rth_i8,
        float(sigma),
        np.int64(persist_ns),
    )


def atr_15m_ticks(
    prices,
    stamps,
    length=ATR_LEN,
    bar_minutes=ATR_BAR_MINUTES,
    *,
    day_ids=None,
    minutes=None,
    rth_mask=None,
):
    """Wilder ATR(length) on completed Eastern bar_minutes bars, forward-filled.

    Returns int32 ticks (quarter-points). 0 until `length` bars have closed.
    Only RTH ticks (09:30–16:00 ET) contribute to bars.
    """
    n = len(prices)
    out = np.zeros(n, dtype=np.int32)
    if n == 0:
        return out

    if day_ids is None or minutes is None or rth_mask is None:
        day_ids, minutes, rth_mask = _eastern_stamp_fields(stamps)

    rth_idx = np.flatnonzero(rth_mask)
    if rth_idx.size == 0:
        return out

    rth_days = day_ids[rth_idx]
    rth_floored = (minutes[rth_idx] // bar_minutes) * bar_minutes
    keys = rth_days * 10_000 + rth_floored
    rth_px = prices[rth_idx]

    # Contiguous run-length grouping preserves exact time-order OHLC when monotonic;
    # fall back to dict only if keys are non-monotonic.
    change = np.empty(keys.size, dtype=np.bool_)
    change[0] = True
    if keys.size > 1:
        change[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(change)
    run_keys = keys[starts]

    if run_keys.size == np.unique(run_keys).size:
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = keys.size
        order = run_keys.tolist()
        bar_h = np.maximum.reduceat(rth_px, starts).tolist()
        bar_l = np.minimum.reduceat(rth_px, starts).tolist()
        bar_c = rth_px[ends - 1].tolist()
    else:
        buckets = {}
        order = []
        for k, px in zip(keys.tolist(), rth_px.tolist()):
            if k not in buckets:
                buckets[k] = [px, px, px]
                order.append(k)
            else:
                cur = buckets[k]
                if px > cur[0]:
                    cur[0] = px
                if px < cur[1]:
                    cur[1] = px
                cur[2] = px
        bar_h = [buckets[k][0] for k in order]
        bar_l = [buckets[k][1] for k in order]
        bar_c = [buckets[k][2] for k in order]

    # Wilder ATR on completed bars
    bar_ns = bar_minutes * 60 * 10_000_000
    bar_end_ts = np.empty(len(order), dtype=np.int64)
    bar_atr_vals = np.empty(len(order), dtype=np.int32)
    prev_close = None
    atr = None
    trs = []
    for idx_b, (key, h, l, c) in enumerate(zip(order, bar_h, bar_l, bar_c)):
        if prev_close is None:
            tr = h - l
        else:
            tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
        trs.append(tr)
        if len(trs) < length:
            atr_val = 0
        elif len(trs) == length:
            atr = sum(trs) / float(length)
            atr_val = int(round(atr))
        else:
            atr = (atr * (length - 1) + tr) / float(length)
            atr_val = int(round(atr))
        prev_close = c

        day_ord, floored = divmod(key, 10_000)
        d = datetime.fromordinal(day_ord).date()
        hh, mm = divmod(floored, 60)
        start = timestamp_100ns(
            datetime.combine(d, clock(hh, mm), tzinfo=EASTERN)
        )
        bar_end_ts[idx_b] = start + bar_ns
        bar_atr_vals[idx_b] = atr_val

    # Vectorized step lookup: map each tick to ATR of the last completed bar.
    pos = np.searchsorted(bar_end_ts, stamps, side="right") - 1
    valid = pos >= 0
    out[valid] = bar_atr_vals[pos[valid]]
    return out


def session_mean_atr_ticks(
    prices, stamps, *, atr=None, day_ids=None, minutes=None, rth_mask=None
):
    """Mean warm RTH ATR(14,15m) for a session, in ticks. 0 if not warm."""
    if atr is None:
        atr = atr_15m_ticks(
            prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth_mask
        )
    warm = atr[atr > 0]
    if len(warm) == 0:
        return 0
    return int(round(float(warm.mean())))


# ---------------------------------------------------------- profile building
def rth_profile_for_session(
    prices, sizes, stamps, base=None, size=None, *, rth_mask=None
):
    """Build a developing profile from 09:30-16:00 Eastern ticks."""
    if base is None:
        base = BASE
    if size is None:
        size = SIZE
    if rth_mask is None:
        _, _, rth_mask = _eastern_stamp_fields(stamps)
    rth_indices = np.flatnonzero(rth_mask)

    if len(rth_indices) == 0:
        raise ValueError("No RTH ticks found in session")

    rth_prices = np.ascontiguousarray(prices[rth_indices], dtype=np.int32)
    rth_sizes = np.ascontiguousarray(sizes[rth_indices], dtype=np.int64)

    rth_poc, rth_vah, rth_val = build_profile(
        rth_prices, rth_sizes, int(base), int(size)
    )

    full_poc = np.full(len(prices), rth_poc[0], dtype=np.int32)
    full_vah = np.full(len(prices), rth_vah[0], dtype=np.int32)
    full_val = np.full(len(prices), rth_val[0], dtype=np.int32)

    rth_lookup = np.full(len(prices), -1, dtype=np.int64)
    rth_lookup[rth_indices] = np.arange(len(rth_indices), dtype=np.int64)
    carried = np.maximum.accumulate(rth_lookup)
    valid = carried >= 0
    full_poc[valid] = rth_poc[carried[valid]]
    full_vah[valid] = rth_vah[carried[valid]]
    full_val[valid] = rth_val[carried[valid]]

    return (
        np.ascontiguousarray(full_poc),
        np.ascontiguousarray(full_vah),
        np.ascontiguousarray(full_val),
    )


@njit(cache=True)
def build_value_area(volume, low, high, poc, total):
    included = volume[poc]
    alo, ahi = poc, poc
    while included * 100 < total * 70:
        above = volume[ahi + 1] if ahi < high else -1
        below = volume[alo - 1] if alo > low else -1
        if above < 0 and below < 0:
            break
        if above >= below:
            ahi += 1
            included += above
        else:
            alo -= 1
            included += below
    return alo, ahi


@njit(cache=True)
def self_test():
    v = np.zeros(11, np.int64)
    for i, x in enumerate((20, 40, 90, 150, 180, 260, 200, 120, 80, 40, 20)):
        v[i] = x
    return build_value_area(v, 0, 10, 5, 1200)


@njit(cache=True)
def build_profile(prices, sizes, base, size):
    n = len(prices)
    poc_o = np.empty(n, np.int32)
    vah_o = np.empty(n, np.int32)
    val_o = np.empty(n, np.int32)
    vol = np.zeros(size, np.int64)
    total, low, high, poc = 0, size, -1, -1
    for i in range(n):
        b = prices[i] - base
        vol[b] += sizes[i]
        total += sizes[i]
        if b < low:
            low = b
        if b > high:
            high = b
        if poc < 0 or vol[b] > vol[poc]:
            poc = b
        elif vol[b] == vol[poc] and b > poc:
            poc = b
        alo, ahi = build_value_area(vol, low, high, poc, total)
        poc_o[i] = poc + base
        val_o[i] = alo + base
        vah_o[i] = ahi + base
    return poc_o, vah_o, val_o


# ----------------------------------------------------------------- simulate
@njit(cache=True)
def simulate(timestamps, prices, poc, vah, val_area, day_ids,
             entry_start, entry_end, flush_instant, execution_model,
             stop_ticks, lots, tp1_ticks,
             use_poc_rung, use_opp_rung, runner_ticks,
             min_poc_dist, move_be, trail_ticks,
             atr_ticks, atr_mult, tp1_min_ticks, tp1_max_ticks,
             tp2_ticks, tp2_at_poc, tp1_lots, entry_ok,
             opp_pull_ticks, be_on_poc,
             tick_cents, commission_cents):
    n = len(prices)

    trades = np.full((MAX_TRADES, STAT0 + 6), -1, np.int64)
    summary = np.zeros(8, np.int64)

    tc, cash, peak, dd, min_eq, min_cash = 0, 0, 0, 0, 0, 0
    position, entry, entry_time = 0, 0, 0
    tp1_hit, best_price, be_poc_armed = 0, 0, 0

    leg_open = np.zeros(MAX_LOTS, np.int64)
    leg_target = np.zeros(MAX_LOTS, np.int64)
    leg_stop = np.zeros(MAX_LOTS, np.int64)
    leg_kind = np.full(MAX_LOTS, -1, np.int64)
    leg_xt = np.full(MAX_LOTS, -1, np.int64)
    leg_xp = np.full(MAX_LOTS, -1, np.int64)
    leg_xr = np.full(MAX_LOTS, -1, np.int64)
    legs = 0

    gross, commission = 0, 0
    bpoc, bvah, bval = 0, 0, 0

    ws, wl, s_arm, l_arm, origin, prev = -1, -1, 0, 0, 0, -1
    cur_day, nday, cooldown = -1, 0, 0

    for i in range(n):
        price = prices[i]
        stamp = timestamps[i]
        day = day_ids[i]
        entered = 0

        if day != cur_day:
            cur_day, nday, cooldown = day, 0, 0

        # ---- session close flush ----
        if position != 0 and stamp >= flush_instant:
            for k in range(legs):
                if leg_open[k] == 1:
                    leg_open[k] = 0
                    leg_xt[k], leg_xp[k], leg_xr[k] = stamp, price, 5
                    ch = (price - entry) * position
                    gross += ch * tick_cents
                    commission += commission_cents
                    cash += ch * tick_cents - commission_cents
            if tc < MAX_TRADES:
                row = trades[tc]
                row[0], row[1], row[2] = entry_time, entry, position
                for k in range(MAX_LOTS):
                    row[LEG_T0 + k] = leg_xt[k] if k < legs else -1
                    row[LEG_P0 + k] = leg_xp[k] if k < legs else -1
                    row[LEG_R0 + k] = leg_xr[k] if k < legs else -1
                row[STAT0], row[STAT0 + 1], row[STAT0 + 2] = bpoc, bvah, bval
                row[STAT0 + 3] = gross
                row[STAT0 + 4] = commission
                row[STAT0 + 5] = gross - commission
                tc += 1
            else:
                summary[1] += 1
            position, legs = 0, 0
            tp1_hit, best_price, be_poc_armed = 0, 0, 0

        # ---- per-leg exits: stop first, then target ----
        if position != 0:
            for k in range(legs):
                if leg_open[k] != 1:
                    continue
                lstop = leg_stop[k]
                s_hit, s_fill = 0, 0
                if position == 1 and price <= lstop:
                    s_hit, s_fill = 1, min(lstop, price) - STOP_SLIP_TICKS
                elif position == -1 and price >= lstop:
                    s_hit, s_fill = 1, max(lstop, price) + STOP_SLIP_TICKS

                if s_hit == 1:
                    leg_open[k] = 0
                    leg_xt[k], leg_xp[k], leg_xr[k] = stamp, s_fill, 2
                    ch = (s_fill - entry) * position
                    gross += ch * tick_cents
                    commission += commission_cents
                    cash += ch * tick_cents - commission_cents
                    continue

                tgt = leg_target[k]
                hit = 0
                if position == 1:
                    if (execution_model == 0 and price >= tgt) or (
                            execution_model == 1 and price > tgt):
                        hit = 1
                else:
                    if (execution_model == 0 and price <= tgt) or (
                            execution_model == 1 and price < tgt):
                        hit = 1
                if hit == 1:
                    leg_open[k] = 0
                    leg_xt[k], leg_xp[k], leg_xr[k] = stamp, tgt, leg_kind[k]
                    ch = (tgt - entry) * position
                    gross += ch * tick_cents
                    commission += commission_cents
                    cash += ch * tick_cents - commission_cents
                    # breakeven: when TP1 fills, every surviving leg's stop
                    # moves to the entry price.
                    if leg_kind[k] == RUNG_TP1:
                        tp1_hit = 1
                        best_price = tgt
                        if move_be:
                            for j in range(legs):
                                if leg_open[j] == 1:
                                    if ((position == 1 and entry > leg_stop[j])
                                            or (position == -1 and entry < leg_stop[j])):
                                        leg_stop[j] = entry
                        if trail_ticks > 0:
                            tstop = best_price - position * trail_ticks
                            for j in range(legs):
                                if leg_open[j] == 1:
                                    if ((position == 1 and tstop > leg_stop[j])
                                            or (position == -1 and tstop < leg_stop[j])):
                                        leg_stop[j] = tstop

            still = 0
            for k in range(legs):
                if leg_open[k] == 1:
                    still = 1
                    break

            if still == 1 and tp1_hit == 1 and trail_ticks > 0:
                if (position == 1 and price > best_price) or (
                        position == -1 and price < best_price):
                    best_price = price
                    tstop = best_price - position * trail_ticks
                    for j in range(legs):
                        if leg_open[j] == 1:
                            if ((position == 1 and tstop > leg_stop[j])
                                    or (position == -1 and tstop < leg_stop[j])):
                                leg_stop[j] = tstop

            if still == 0:
                if tc < MAX_TRADES:
                    row = trades[tc]
                    row[0], row[1], row[2] = entry_time, entry, position
                    for k in range(MAX_LOTS):
                        row[LEG_T0 + k] = leg_xt[k] if k < legs else -1
                        row[LEG_P0 + k] = leg_xp[k] if k < legs else -1
                        row[LEG_R0 + k] = leg_xr[k] if k < legs else -1
                    row[STAT0], row[STAT0 + 1], row[STAT0 + 2] = bpoc, bvah, bval
                    row[STAT0 + 3] = gross
                    row[STAT0 + 4] = commission
                    row[STAT0 + 5] = gross - commission
                    tc += 1
                else:
                    summary[1] += 1
                position, legs = 0, 0
                tp1_hit, best_price, be_poc_armed = 0, 0, 0

        # ---- BE once price reaches entry-time POC (trade direction) ----
        if (position != 0 and be_on_poc == 1 and be_poc_armed == 0
                and ((position == 1 and price >= bpoc)
                     or (position == -1 and price <= bpoc))):
            be_poc_armed = 1
            for j in range(legs):
                if leg_open[j] == 1:
                    if ((position == 1 and entry > leg_stop[j])
                            or (position == -1 and entry < leg_stop[j])):
                        leg_stop[j] = entry

        # ---- entry ----
        if (position == 0 and i > 0
                and stamp >= entry_start and stamp < entry_end
                and stamp >= cooldown and nday < MAX_DAILY_TRADES):
            sh = 0
            lo = 0
            if (ws >= 0 and prev < ws
                    and ((execution_model == 0 and price >= ws) or (
                         execution_model == 1 and price > ws))):
                sh = 1
            if (wl >= 0 and prev > wl
                    and ((execution_model == 0 and price <= wl) or (
                         execution_model == 1 and price < wl))):
                lo = 1

            if sh == 1 and lo == 1:
                summary[2] += 1
            elif sh == 1 or lo == 1:
                if tc >= MAX_TRADES:
                    summary[1] += 1
                else:
                    is_short = sh == 1
                    cand = ws if is_short else wl
                    cpoc = poc[i - 1]
                    cvah = vah[i - 1]
                    cval = val_area[i - 1]
                    trig = cvah if is_short else cval

                    if abs(cpoc - trig) >= min_poc_dist:
                        # Impulse / trend filter (session VWAP ± σ bands).
                        # Blocked entries still update crossing state below.
                        blocked = entry_ok[i] == 0
                        eff_tp1 = tp1_ticks
                        if not blocked and atr_mult > 0.0:
                            a = int(atr_ticks[i])
                            if a <= 0:
                                # ATR not warm yet — skip this cross.
                                blocked = True
                            else:
                                raw = int(round(a * atr_mult))
                                if raw < tp1_min_ticks:
                                    raw = tp1_min_ticks
                                if raw > tp1_max_ticks:
                                    raw = tp1_max_ticks
                                eff_tp1 = raw

                        if not blocked:
                            entered = 1
                            position = -1 if is_short else 1
                            entry = cand
                            entry_time = stamp
                            bpoc, bvah, bval = cpoc, cvah, cval
                            stop = entry - position * stop_ticks

                            legs = 0
                            leg_open[:] = 0
                            leg_xt[:] = -1
                            leg_xp[:] = -1
                            leg_xr[:] = -1
                            leg_kind[:] = -1
                            leg_target[:] = 0
                            leg_stop[:] = 0
                            tp1_hit, best_price, be_poc_armed = 0, 0, 0

                            ptarget = entry
                            n_tp1 = tp1_lots if tp1_lots > 0 else 1
                            if n_tp1 > lots:
                                n_tp1 = lots
                            for k in range(lots):
                                rp, kind = 0, -1
                                if k < n_tp1 and eff_tp1 > 0:
                                    # One or more lots share the same TP1 price.
                                    rp = entry + position * eff_tp1
                                    kind = RUNG_TP1
                                elif k == n_tp1 and tp2_at_poc == 1:
                                    rp, kind = cpoc, RUNG_POC
                                elif k == n_tp1 and tp2_ticks > 0:
                                    rp = entry + position * (eff_tp1 + tp2_ticks)
                                    kind = RUNG_FIXED
                                elif k == n_tp1 and use_poc_rung:
                                    rp, kind = cpoc, RUNG_POC
                                elif use_opp_rung and (
                                        k >= n_tp1
                                        or (k >= 1 and use_poc_rung)):
                                    rp = cval if position == -1 else cvah
                                    if opp_pull_ticks != 0:
                                        # +pull toward entry; -push beyond VA edge.
                                        rp = rp - position * opp_pull_ticks
                                    kind = RUNG_OPP
                                elif runner_ticks > 0:
                                    rp = entry + position * runner_ticks
                                    kind = RUNG_FIXED
                                else:
                                    break

                                gap = (rp - ptarget) * position
                                # Allow multiple lots at the exact same TP1.
                                same_tp1 = (
                                    kind == RUNG_TP1 and gap == 0 and legs > 0
                                    and leg_kind[legs - 1] == RUNG_TP1
                                )
                                if gap < MIN_RUNG_GAP_TICKS and not same_tp1:
                                    if runner_ticks > 0 and kind == RUNG_OPP:
                                        rp = entry + position * runner_ticks
                                        kind = RUNG_FIXED
                                        gap = (rp - ptarget) * position
                                    if gap < MIN_RUNG_GAP_TICKS:
                                        continue

                                leg_target[k] = rp
                                leg_kind[k] = kind
                                leg_open[k] = 1
                                leg_stop[k] = stop
                                legs += 1
                                ptarget = rp

                            if legs == 0:
                                position = 0
                                entered = 0
                            else:
                                gross = 0
                                commission = legs * commission_cents
                                cash -= commission
                                nday += 1
                                cooldown = stamp + COOLDOWN_100NS

        # ---- crossing-state update ----
        if i > 0 and entered == 0:
            ppoc = poc[i - 1]
            cu = origin == -1 and price > ppoc
            cd = origin == 1 and price < ppoc
            if price > ppoc:
                origin = 1
            elif price < ppoc:
                origin = -1
            if cu:
                s_arm, l_arm = 1, 0
            elif cd:
                l_arm, s_arm = 1, 0
            if poc[i] != ppoc:
                if price > poc[i]:
                    origin = 1
                elif price < poc[i]:
                    origin = -1
                else:
                    origin = 0
        elif i == 0:
            origin = 1 if price > poc[i] else (-1 if price < poc[i] else 0)

        if entered == 1:
            s_arm, l_arm = 0, 0

        # Stale outside-VA: if we leave through VAL/VAH without filling,
        # drop the arm. A reclaim→retest must not fire; re-arm only via a
        # fresh POC cross (which arms the opposite side).
        if position == 0 and entered == 0:
            if l_arm == 1 and price <= val_area[i]:
                l_arm = 0
            if s_arm == 1 and price >= vah[i]:
                s_arm = 0

        prev = price
        ws = -1
        wl = -1
        if position == 0 and s_arm == 1 and price < vah[i]:
            ws = vah[i]
        if position == 0 and l_arm == 1 and price > val_area[i]:
            wl = val_area[i]

        openval = 0
        for k in range(legs):
            if leg_open[k] == 1:
                openval += (price - entry) * position * tick_cents
                openval -= commission_cents
        eq = cash + openval
        if eq > peak:
            peak = eq
        if peak - eq > dd:
            dd = peak - eq
        if eq < min_eq:
            min_eq = eq
        # Realized only: hole below the cash balance at the start of the day.
        if cash < min_cash:
            min_cash = cash

    # ---- end-of-file force close ----
    if position != 0:
        fp = prices[n - 1]
        ft = timestamps[n - 1]
        fill = fp - STOP_SLIP_TICKS if position == 1 else fp + STOP_SLIP_TICKS
        for k in range(legs):
            if leg_open[k] == 1:
                leg_open[k] = 0
                leg_xt[k], leg_xp[k], leg_xr[k] = ft, fill, 4
                ch = (fill - entry) * position
                gross += ch * tick_cents
                commission += commission_cents
                cash += ch * tick_cents - commission_cents
        if tc < MAX_TRADES:
            row = trades[tc]
            row[0], row[1], row[2] = entry_time, entry, position
            for k in range(MAX_LOTS):
                row[LEG_T0 + k] = leg_xt[k] if k < legs else -1
                row[LEG_P0 + k] = leg_xp[k] if k < legs else -1
                row[LEG_R0 + k] = leg_xr[k] if k < legs else -1
            row[STAT0], row[STAT0 + 1], row[STAT0 + 2] = bpoc, bvah, bval
            row[STAT0 + 3] = gross
            row[STAT0 + 4] = commission
            row[STAT0 + 5] = gross - commission
            tc += 1
        else:
            summary[1] += 1

    if cash < min_cash:
        min_cash = cash
    summary[0], summary[3], summary[4], summary[5] = tc, cash, dd, min_eq
    summary[6] = -min_cash
    return trades[:tc], summary


# --------------------------------------------------------------------- main
def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sessions(manifest_or_path, limit):
    if isinstance(manifest_or_path, dict):
        manifest = manifest_or_path
    else:
        manifest = load_manifest(Path(manifest_or_path))
    sel = [r for r in manifest["sessions"] if r["include_in_primary"]]
    if limit is not None:
        sel = sel[:limit]
    return sel


def empty_bucket():
    return {"net": 0, "trades": 0, "wins": 0, "losses": 0,
            "win_cents": 0, "loss_cents": 0, "dd": 0, "days": []}


def analyze_prop_firm(
    days,
    dd_limit=PROP_DD_LIMIT_CENTS,
    target=PROP_TARGET_CENTS,
    cap_floor_at_zero=True,
    mode="combine",
):
    """Evaluate EOD trailing drawdown and prop-firm outcomes.

    days: list of (day_str, day_net_cents, intraday_dd_cents, min_eq_cents)

    mode="combine" (Trading Combine / eval):
      - MLL trails best EOD balance by dd_limit, locks at $0 once HWM ≥ dd_limit
      - PASS if balance hits `target` ($3k) before touching MLL
      - FAIL if MLL hit; OPEN if sample ends first

    mode="xfa" (50K Express Funded Account):
      - Same trailing MLL lock-at-$0 behavior (no Combine profit target)
      - SURVIVE if MLL never hit through end of sample; FAIL if hit
      - pass_rate = fraction of start days that SURVIVE (never blow up)

    cap_floor_at_zero: floor = min(hwm - dd_limit, 0) so MLL never rises
                       above the $0 starting balance (Topstep trailing MLL).
    """
    cum_pnl = 0
    best_eod = 0
    max_eod_dd = 0
    max_close_dd = 0
    max_daily_dd = 0
    max_day_start_dd = 0
    worst_day = 0
    curve = []

    for row in days:
        day, dnet, intraday_dd, min_eq = row[0], row[1], row[2], row[3]
        realized_dd = row[4] if len(row) > 4 else 0
        intraday_low = cum_pnl + min_eq
        realized_low = cum_pnl - realized_dd
        max_eod_dd = max(max_eod_dd, best_eod - intraday_low)
        max_close_dd = max(max_close_dd, best_eod - realized_low)
        max_daily_dd = max(max_daily_dd, intraday_dd)
        max_day_start_dd = max(max_day_start_dd, realized_dd)
        worst_day = min(worst_day, dnet)

        cum_pnl += dnet
        best_eod = max(best_eod, cum_pnl)
        max_eod_dd = max(max_eod_dd, best_eod - cum_pnl)
        max_close_dd = max(max_close_dd, best_eod - cum_pnl)
        curve.append((
            day, dnet, cum_pnl, best_eod, best_eod - intraday_low, realized_dd,
        ))

    def mll_floor(hwm):
        if cap_floor_at_zero:
            return min(hwm - dd_limit, 0)
        return hwm - dd_limit

    def run_eval(start_idx):
        bal, hwm = 0, 0
        for step, row in enumerate(days[start_idx:], 1):
            dnet, min_eq = row[1], row[3]
            floor = mll_floor(hwm)
            if bal + min_eq <= floor:
                return "FAIL", step
            bal += dnet
            if bal <= floor:
                return "FAIL", step
            hwm = max(hwm, bal)
            if mode == "combine" and bal >= target:
                return "PASS", step
        if mode == "xfa":
            return "SURVIVE", len(days) - start_idx
        return "OPEN", len(days) - start_idx

    if not days:
        return {
            "max_daily_dd": 0, "worst_day": 0, "max_eod_dd": 0,
            "max_close_dd": 0, "max_day_start_dd": 0,
            "eval_d1": "OPEN(0d)", "pass_rate": None, "curve": [],
        }

    d1_status, d1_days = run_eval(0)
    good = bad = 0
    for idx in range(len(days)):
        st, _ = run_eval(idx)
        if mode == "combine":
            if st == "PASS":
                good += 1
            elif st == "FAIL":
                bad += 1
        else:  # xfa
            if st == "SURVIVE":
                good += 1
            elif st == "FAIL":
                bad += 1
    resolved = good + bad
    pass_rate = round(good / resolved, 3) if resolved > 0 else None

    return {
        "max_daily_dd": round(max_daily_dd / 100, 2),
        "worst_day": round(worst_day / 100, 2),
        "max_eod_dd": round(max_eod_dd / 100, 2),
        "max_close_dd": round(max_close_dd / 100, 2),
        "max_day_start_dd": round(max_day_start_dd / 100, 2),
        "eval_d1": f"{d1_status}({d1_days}d)",
        "pass_rate": pass_rate,
        "curve": curve,
    }


def select_variants(
    family: str | None,
    only: list[str] | None,
    instrument: str = "mnq",
):
    catalog = {
        "legacy": LEGACY_VARIANTS,
        "static_tp1": STATIC_TP1_VARIANTS,
        "atr_tp1": ATR_TP1_VARIANTS,
        "three_lot": THREE_LOT_VARIANTS,
        "scale_out": SCALE_OUT_VARIANTS,
        "vwap_filter": VWAP_FILTER_VARIANTS,
        "runner_pull": RUNNER_PULL_VARIANTS,
        "runner_push": RUNNER_PUSH_VARIANTS,
        "be_poc": BE_POC_VARIANTS,
        "be_push": BE_PUSH_VARIANTS,
        "champion": CHAMPION_VARIANTS,
        "champion_nofri": CHAMPION_NOFRI_VARIANTS,
        "atr5": ATR5_VARIANTS,
        "live_champion": live_champion_variants(instrument),
        "mes_stops": mes_stop_variants(),
        "mes_push": mes_push_variants(),
        "tp_study": (
            STATIC_TP1_VARIANTS + ATR_TP1_VARIANTS[1:] + THREE_LOT_VARIANTS[1:]
            + SCALE_OUT_VARIANTS[1:]
        ),
        "all": (
            LEGACY_VARIANTS
            + STATIC_TP1_VARIANTS[1:]
            + ATR_TP1_VARIANTS[1:]
            + THREE_LOT_VARIANTS[1:]
            + SCALE_OUT_VARIANTS[1:]
            + VWAP_FILTER_VARIANTS[1:]
            + RUNNER_PULL_VARIANTS[1:]
            + RUNNER_PUSH_VARIANTS[1:]
            + BE_POC_VARIANTS[1:]
            + BE_PUSH_VARIANTS[1:]
            + CHAMPION_NOFRI_VARIANTS
            + ATR5_VARIANTS
            + live_champion_variants(instrument)
        ),
    }
    # De-dupe by name, first wins (keeps control once in tp_study).
    if family:
        if family not in catalog:
            raise SystemExit(
                f"unknown family {family!r}; choose from {sorted(catalog)}"
            )
        raw = catalog[family]
    else:
        raw = LEGACY_VARIANTS
    seen = set()
    variants = []
    for v in raw:
        if v.name in seen:
            continue
        seen.add(v.name)
        variants.append(v)
    if only:
        wanted = set(only)
        variants = [v for v in variants if v.name in wanted]
        if not variants:
            names = ", ".join(sorted(seen) or [v.name for v in LEGACY_VARIANTS])
            raise SystemExit(f"no variants matched {only}\navailable: {names}")
    return variants


def neighbor_median_report(rows, family_prefix_pts):
    """Plateau check for static TP1_*pt variants (touch fill)."""
    by_pts = {}
    for r in rows:
        if r["fill"] != "touch":
            continue
        name = r["variant"]
        if name.startswith("TP1_") and name.endswith("pt"):
            try:
                pts = int(name[4:-2])
            except ValueError:
                continue
            by_pts[pts] = r["net_dollars"]
        elif name == "K_two_lot_60":
            by_pts[20] = r["net_dollars"]  # control lands on 20pt cell
    if len(by_pts) < 3:
        return
    pts_sorted = sorted(by_pts)
    print("\nstatic TP1 plateau (touch net $, neighbor median):")
    print(f"{'pts':>5}{'net':>12}{'nbr_med':>12}")
    for i, pts in enumerate(pts_sorted):
        nets = [by_pts[pts]]
        if i > 0:
            nets.append(by_pts[pts_sorted[i - 1]])
        if i + 1 < len(pts_sorted):
            nets.append(by_pts[pts_sorted[i + 1]])
        med = float(np.median(nets))
        print(f"{pts:>5}{by_pts[pts]:>12,.2f}{med:>12,.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=Path, default=Path("output/sessions"))
    ap.add_argument("--out", type=Path, default=Path("output/sweep"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="*",
                    help="variant names to run, e.g. O_be_30")
    ap.add_argument(
        "--family",
        choices=(
            "legacy", "static_tp1", "atr_tp1", "three_lot", "scale_out",
            "vwap_filter", "runner_pull", "runner_push", "be_poc",
            "be_push", "champion", "champion_nofri", "atr5",
            "live_champion", "mes_stops", "mes_push", "tp_study", "all",
        ),
        default="legacy",
        help="variant family (default: legacy)",
    )
    ap.add_argument(
        "--instrument",
        choices=("mnq", "mes", "auto"),
        default="auto",
        help="tick value + champion geometry (auto = manifest/instrument)",
    )
    ap.add_argument(
        "--fill",
        choices=("both", "touch", "trade_through"),
        default="both",
        help="which fill models to run",
    )
    ap.add_argument(
        "--prop",
        choices=("combine", "xfa"),
        default="combine",
        help="prop eval: combine=$3k target+$2k trailing MLL; "
             "xfa=$2k trailing MLL lock@0, no profit target (survive)",
    )
    args = ap.parse_args()

    manifest = load_manifest(args.sessions / "manifest.json")
    sel = load_sessions(manifest, args.limit)
    if not sel:
        raise SystemExit("No primary sessions found.")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.instrument == "auto":
        instrument = str(manifest.get("instrument") or "mnq").lower()
    else:
        instrument = args.instrument
    inst = get_instrument(instrument)
    champ = champion_params(instrument)
    tick_cents = int(manifest.get("tick_cents") or champ["tick_cents"])
    hist_base = int(manifest.get("base") or inst["default_base"])
    hist_size = int(manifest.get("size") or inst["default_size"])
    tp1_min_default = int(champ["tp1_min_ticks"]) if instrument == "mes" else TP1_MIN_TICKS

    print("value-area self-test...", flush=True)
    if tuple(self_test()) != (3, 7):
        raise SystemExit(f"self-test failed: {self_test()}")
    print("self-test passed\n", flush=True)

    variants = select_variants(args.family, args.only, instrument=instrument)
    fill_models = FILL_MODELS
    if args.fill == "touch":
        fill_models = ((0, "touch"),)
    elif args.fill == "trade_through":
        fill_models = ((1, "trade_through"),)

    need_atr = any(v.atr_mult > 0 for v in variants)
    need_lookback = any(getattr(v, "atr_lookback_days", 0) > 0 for v in variants)
    need_vwap = any(v.vwap_sigma > 0 for v in variants)
    print(
        f"instrument={instrument} tick_cents={tick_cents} "
        f"hist={hist_base}+{hist_size} family={args.family} "
        f"variants={len(variants)} sessions={len(sel)} atr={need_atr} "
        f"lookback={need_lookback} vwap={need_vwap} prop={args.prop}",
        flush=True,
    )

    buckets = {}
    for v in variants:
        for _, fill in fill_models:
            buckets[f"{v.name}|{fill}"] = empty_bucket()

    atr_history = []  # completed session mean ATR ticks (RTH trading days)
    started = time.perf_counter()
    for si, s in enumerate(sel, 1):
        day = s["date_eastern"]
        data = np.load(args.sessions / s["file"])
        prices = np.ascontiguousarray(data["last"], dtype=np.int32)
        if prices.size == 0:
            print(f"[{si}/{len(sel)}] {day}  skip (empty tick data)", flush=True)
            continue
        lo_px, hi_px = int(prices.min()), int(prices.max())
        # Prefer manifest window; else fit this session with pad.
        base, size = hist_base, hist_size
        if lo_px < base or hi_px >= base + size:
            from instruments import price_window as _pw
            base, size = _pw(lo_px, hi_px)
            print(
                f"[{si}/{len(sel)}] {day}  resize hist -> {base}+{size}",
                flush=True,
            )
        stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
        sizes = np.ascontiguousarray(data["volume"], dtype=np.int64)
        day_ids, minutes, rth_mask = _eastern_stamp_fields(stamps)

        date = datetime.fromisoformat(day).date()
        ee = timestamp_100ns(datetime.combine(date, ENTRY_END, tzinfo=EASTERN))
        fl = timestamp_100ns(datetime.combine(date, RTH_END, tzinfo=EASTERN))

        try:
            poc, vah, val = rth_profile_for_session(
                prices, sizes, stamps, base=base, size=size, rth_mask=rth_mask
            )
        except ValueError as exc:
            print(f"[{si}/{len(sel)}] {day}  skip ({exc})", flush=True)
            continue

        need_intraday_atr = any(
            v.atr_mult > 0 and int(getattr(v, "atr_lookback_days", 0) or 0) <= 0
            for v in variants
        )
        if need_lookback or need_intraday_atr:
            atr_intraday = atr_15m_ticks(
                prices, stamps, day_ids=day_ids, minutes=minutes, rth_mask=rth_mask
            )
            day_atr = session_mean_atr_ticks(prices, stamps, atr=atr_intraday)
            if not need_intraday_atr:
                atr_intraday = np.zeros(len(prices), dtype=np.int32)
        else:
            day_atr = 0
            atr_intraday = np.zeros(len(prices), dtype=np.int32)

        # Cache VWAP masks by (sigma, persist) so variants share work.
        vwap_cache = {}

        for v in variants:
            es = timestamp_100ns(datetime.combine(
                date, clock(v.entry_hour, v.entry_minute), tzinfo=EASTERN))
            if v.vwap_sigma > 0:
                key = (float(v.vwap_sigma), int(v.vwap_persist_secs))
                if key not in vwap_cache:
                    vwap_cache[key] = session_vwap_entry_ok(
                        prices, sizes, stamps,
                        sigma=key[0], persist_secs=key[1], rth_mask=rth_mask,
                    )
                entry_ok = vwap_cache[key].copy()
            else:
                entry_ok = np.ones(len(prices), dtype=np.int8)
            if getattr(v, "no_friday", False) and date.weekday() == 4:
                entry_ok[:] = 0

            lookback_n = int(getattr(v, "atr_lookback_days", 0) or 0)
            if v.atr_mult > 0 and lookback_n > 0:
                if len(atr_history) < lookback_n:
                    entry_ok[:] = 0
                    atr = np.zeros(len(prices), dtype=np.int32)
                else:
                    look = int(round(float(np.mean(atr_history[-lookback_n:]))))
                    atr = np.full(len(prices), look, dtype=np.int32)
            elif v.atr_mult > 0:
                atr = atr_intraday
            else:
                atr = np.zeros(len(prices), dtype=np.int32)

            tp1_max = int(getattr(v, "tp1_max_ticks", 0) or 0) or (
                int(champ["tp1_max_ticks"]) if args.family == "live_champion"
                else TP1_MAX_TICKS
            )
            tp1_min = (
                int(champ["tp1_min_ticks"])
                if args.family == "live_champion"
                else tp1_min_default
            )
            for model, fill in fill_models:
                trades, summary = simulate(
                    stamps, prices, poc, vah, val, day_ids,
                    es, ee, fl, model,
                    v.stop_ticks, v.lots, v.tp1_ticks,
                    v.use_poc_rung, v.use_opp_rung, v.runner_ticks,
                    v.min_poc_dist, v.move_be, v.trail_ticks,
                    atr, float(v.atr_mult), tp1_min, tp1_max,
                    int(v.tp2_ticks), 1 if v.tp2_at_poc else 0,
                    int(getattr(v, "tp1_lots", 1) or 1),
                    entry_ok,
                    int(getattr(v, "opp_pull_ticks", 0) or 0),
                    1 if getattr(v, "be_on_poc", False) else 0,
                    int(tick_cents), int(COMMISSION_CENTS),
                )
                b = buckets[f"{v.name}|{fill}"]
                dnet = 0
                for t in trades:
                    net = int(t[NET_COL])
                    dnet += net
                    b["trades"] += 1
                    if net > 0:
                        b["wins"] += 1
                        b["win_cents"] += net
                    else:
                        b["losses"] += 1
                        b["loss_cents"] += -net
                b["net"] += dnet
                b["dd"] = max(b["dd"], int(summary[4]))
                b["days"].append((
                    day, dnet, int(summary[4]), int(summary[5]), int(summary[6]),
                ))
        if day_atr > 0:
            atr_history.append(day_atr)
        print(f"[{si}/{len(sel)}] {day}", flush=True)

    equity_rows = []
    rows = []
    for key, b in buckets.items():
        n = b["trades"]
        name, fill = key.split("|")
        pf = analyze_prop_firm(b["days"], mode=args.prop)
        for day, dnet, cum_pnl, best_eod, eod_dd, day_start_dd in pf["curve"]:
            equity_rows.append(dict(
                variant=name, fill=fill, date=day,
                day_pnl=round(dnet / 100, 2),
                cum_pnl=round(cum_pnl / 100, 2),
                best_eod=round(best_eod / 100, 2),
                eod_dd=round(eod_dd / 100, 2),
                day_start_dd=round(day_start_dd / 100, 2),
            ))
        if n == 0:
            rows.append(dict(
                variant=name, fill=fill, trades=0, net_dollars=0,
                win_rate=None, avg_win=None, avg_loss=None,
                expectancy=None, profit_factor=None,
                max_daily_dd=0, worst_day=0, max_eod_dd=0,
                max_close_dd=0, max_day_start_dd=0,
                eval_d1=pf["eval_d1"], pass_rate=None,
            ))
            continue
        w = max(b["wins"], 1)
        l = max(b["losses"], 1)
        aw = b["win_cents"] / w / 100
        al = b["loss_cents"] / l / 100
        rows.append(dict(
            variant=name, fill=fill, trades=n,
            net_dollars=round(b["net"] / 100, 2),
            win_rate=round(b["wins"] / n, 3),
            avg_win=round(aw, 2),
            avg_loss=round(al, 2),
            expectancy=round(b["net"] / n / 100, 2),
            profit_factor=round(b["win_cents"] / max(b["loss_cents"], 1), 2),
            max_daily_dd=pf["max_daily_dd"],
            worst_day=pf["worst_day"],
            max_eod_dd=pf["max_eod_dd"],
            max_close_dd=pf["max_close_dd"],
            max_day_start_dd=pf["max_day_start_dd"],
            eval_d1=pf["eval_d1"],
            pass_rate=pf["pass_rate"],
        ))

    cols = [
        "variant", "fill", "trades", "net_dollars", "win_rate",
        "avg_win", "avg_loss", "expectancy", "profit_factor",
        "max_daily_dd", "worst_day", "max_eod_dd",
        "max_close_dd", "max_day_start_dd", "eval_d1", "pass_rate",
    ]
    with (args.out / "sweep_summary.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    eq_cols = ["variant", "fill", "date", "day_pnl", "cum_pnl",
               "best_eod", "eod_dd", "day_start_dd"]
    with (args.out / "daily_equity.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=eq_cols)
        wr.writeheader()
        wr.writerows(equity_rows)

    print("\n" + "=" * 106)
    has_tt = any(r["fill"] == "trade_through" for r in rows)
    if has_tt:
        print(f"{'variant':<18}{'touch net':>11}{'t/t net':>11}{'trades':>7}"
              f"{'win%':>7}{'PF':>6}{'dayDD':>9}{'eodDD':>9}{'eval_d1':>12}{'pass%':>8}")
    else:
        print(f"{'variant':<18}{'net':>11}{'trades':>7}"
              f"{'win%':>7}{'PF':>6}{'dayDD':>9}{'eodDD':>9}{'eval_d1':>12}{'pass%':>8}")
    print("-" * 106)
    by_var = {}
    for r in rows:
        by_var.setdefault(r["variant"], {})[r["fill"]] = r
    for v in variants:
        fills = by_var[v.name]
        t = fills.get("touch") or next(iter(fills.values()))
        pr = f"{t['pass_rate'] * 100:.1f}%" if t["pass_rate"] is not None else "n/a"
        if has_tt:
            tt = fills.get("trade_through", t)
            print(f"{v.name:<18}{t['net_dollars']:>11,.2f}"
                  f"{tt['net_dollars']:>11,.2f}"
                  f"{t['trades']:>7}"
                  f"{(t['win_rate'] or 0) * 100:>6.1f}%"
                  f"{(t['profit_factor'] or 0):>6.2f}"
                  f"{t['max_daily_dd']:>9,.2f}"
                  f"{t['max_eod_dd']:>9,.2f}"
                  f"{t['eval_d1']:>12}"
                  f"{pr:>8}")
        else:
            print(f"{v.name:<18}{t['net_dollars']:>11,.2f}"
                  f"{t['trades']:>7}"
                  f"{(t['win_rate'] or 0) * 100:>6.1f}%"
                  f"{(t['profit_factor'] or 0):>6.2f}"
                  f"{t['max_daily_dd']:>9,.2f}"
                  f"{t['max_eod_dd']:>9,.2f}"
                  f"{t['eval_d1']:>12}"
                  f"{pr:>8}")
    print("=" * 106)
    if args.family in ("static_tp1", "tp_study", "all"):
        neighbor_median_report(rows, None)
    print(f"\nelapsed {time.perf_counter() - started:.1f}s")
    print(f"written: {args.out / 'sweep_summary.csv'}")
    print(f"written: {args.out / 'daily_equity.csv'}")


if __name__ == "__main__":
    main()