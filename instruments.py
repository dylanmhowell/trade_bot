"""Instrument profiles for MNQ / MES (dollar-matched champion geometry)."""

from __future__ import annotations

from typing import Any


# MNQ $2/pt, MES $5/pt → fixed distances scale by 2/5 = 0.4 for same dollar risk.
INSTRUMENTS: dict[str, dict[str, Any]] = {
    "mnq": {
        "name": "MNQ",
        "symbol_search": "MNQ",
        "tick_size": 0.25,
        "tick_cents": 50,           # $0.50 / tick
        "point_value_cents": 200,   # $2 / point
        "stop_pts": 60,
        "push_pts": 25,
        "min_poc_pts": 30,
        "tp1_fallback_pts": 40,
        "tp1_min_pts": 15,
        "tp1_max_pts": 100,
        # Histogram defaults (quarter-point ticks); convert may override
        "default_base": 60_000,
        "default_size": 100_000,
    },
    "mes": {
        "name": "MES",
        "symbol_search": "MES",
        "tick_size": 0.25,
        "tick_cents": 125,          # $1.25 / tick
        "point_value_cents": 500,   # $5 / point
        # Tighter than dollar-matched 24pt so absolute risk can sit below MNQ
        # ($60/lot @ 12pt). Research favored ~5–10pt; 12pt is a live middle ground.
        "stop_pts": 12,             # $60 / lot
        "push_pts": 0,              # no runner push (MES push sweep: 0 best)
        "min_poc_pts": 6,           # $30
        "tp1_fallback_pts": 16,     # ~$80
        "tp1_min_pts": 6,           # $30
        "tp1_max_pts": 40,          # $200
        "default_base": 20_000,
        "default_size": 40_000,
    },
}


def get_instrument(key: str) -> dict[str, Any]:
    k = (key or "mnq").strip().lower()
    if k not in INSTRUMENTS:
        raise KeyError(f"Unknown instrument {key!r}; choose from {list(INSTRUMENTS)}")
    return dict(INSTRUMENTS[k])


def pts_to_ticks(pts: float) -> int:
    return int(round(float(pts) * 4.0))


def point_value_dollars(instrument: str) -> float:
    return float(get_instrument(instrument)["point_value_cents"]) / 100.0


# Per-instrument dollar stop-risk ladders (slider index 1–4).
# MES floor is lower: smaller $/trade is viable given $5/pt + tighter ATR/stops.
RISK_STEPS_BY_INSTRUMENT: dict[str, tuple[float, ...]] = {
    "mnq": (120.0, 240.0, 480.0, 720.0),  # 1–6 lots @ $120/lot (60pt)
    "mes": (60.0, 120.0, 240.0, 480.0),   # 1–8 lots @ $60/lot (12pt)
}


def risk_steps_dollars(instrument: str) -> tuple[float, ...]:
    key = (instrument or "mnq").strip().lower()
    return RISK_STEPS_BY_INSTRUMENT.get(key, RISK_STEPS_BY_INSTRUMENT["mnq"])


def base_stop_risk_dollars(instrument: str = "mnq") -> float:
    """Smallest slider step for this instrument."""
    return float(risk_steps_dollars(instrument)[0])


def risk_dollars_for_scale(instrument: str, scale: int) -> float:
    """Map slider index 1–4 → that instrument's dollar ladder."""
    steps = risk_steps_dollars(instrument)
    idx = max(1, min(len(steps), int(scale))) - 1
    return float(steps[idx])


def stop_risk_per_lot_dollars(
    instrument: str, stop_pts: float | None = None
) -> float:
    inst = get_instrument(instrument)
    pts = float(inst["stop_pts"] if stop_pts is None else stop_pts)
    return pts * (float(inst["point_value_cents"]) / 100.0)


def lots_for_dollar_scale(
    instrument: str,
    scale: int,
    *,
    stop_pts: float | None = None,
) -> dict[str, Any]:
    """Map risk slider → lots using each instrument's dollar ladder.

    Prefer even lots when ≥2 (50/50 TP1/runner). Allow 1 lot at the floor
    (entire size on TP1, no runner).
    """
    key = (instrument or "mnq").strip().lower()
    scale = max(1, min(4, int(scale)))
    steps = risk_steps_dollars(key)
    per_lot = stop_risk_per_lot_dollars(key, stop_pts)
    target = risk_dollars_for_scale(key, scale)
    if per_lot <= 0:
        lots = max(1, int(round(target / base_stop_risk_dollars(key))))
    else:
        lots = max(1, int(round(target / per_lot)))
        if lots >= 2 and lots % 2 == 1:
            down, up = max(1, lots - 1), lots + 1
            lots = (
                down
                if abs(down * per_lot - target) <= abs(up * per_lot - target)
                else up
            )
    lots = max(1, int(lots))
    if lots == 1:
        tp1_lots, runner_lots = 1, 0
    else:
        tp1_lots = max(1, lots // 2)
        runner_lots = max(1, lots - tp1_lots)
    return {
        "size_scale": scale,
        "lots": lots,
        "tp1_lots": tp1_lots,
        "runner_lots": runner_lots,
        "base_risk_dollars": base_stop_risk_dollars(key),
        "target_risk_dollars": target,
        "stop_risk_dollars": lots * per_lot,
        "stop_risk_per_lot_dollars": per_lot,
        "point_value_dollars": point_value_dollars(key),
        "risk_steps_dollars": list(steps),
    }


def champion_params(instrument: str) -> dict[str, Any]:
    """Dollar-matched ATR5 + BE + push + no Friday params in ticks."""
    inst = get_instrument(instrument)
    push = pts_to_ticks(inst["push_pts"])
    sizing = lots_for_dollar_scale(instrument, 1, stop_pts=inst["stop_pts"])
    return {
        "instrument": inst["name"].lower(),
        "tick_cents": int(inst["tick_cents"]),
        "point_value_cents": int(inst["point_value_cents"]),
        "stop_ticks": pts_to_ticks(inst["stop_pts"]),
        "lots": int(sizing["lots"]),
        "tp1_lots": int(sizing["tp1_lots"]),
        "tp1_ticks": pts_to_ticks(inst["tp1_fallback_pts"]),
        "move_be": True,
        "opp_pull_ticks": -push,
        "min_poc_dist": pts_to_ticks(inst["min_poc_pts"]),
        "no_friday": True,
        "atr_mult": 0.75,
        "atr_lookback_days": 5,
        "tp1_min_ticks": pts_to_ticks(inst["tp1_min_pts"]),
        "tp1_max_ticks": pts_to_ticks(inst["tp1_max_pts"]),
        "symbol_search": inst["symbol_search"],
    }


def price_window(lo_ticks: int, hi_ticks: int, pad_ticks: int = 2_000) -> tuple[int, int]:
    """Histogram [base, base+size) covering observed tick prices."""
    base = max(0, int(lo_ticks) - int(pad_ticks))
    # Align base down to 1000 for stable manifests
    base = (base // 1000) * 1000
    top = int(hi_ticks) + int(pad_ticks)
    size = top - base
    # Round size up to 1000
    size = ((size + 999) // 1000) * 1000
    if size < 1000:
        size = 1000
    return base, size
