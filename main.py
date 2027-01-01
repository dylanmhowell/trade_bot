"""FastAPI backend for K_two_lot_60 strategy with Topstep API."""

import asyncio
import json
import logging
import struct
import time as monotonic_time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as clock, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from zoneinfo import ZoneInfo

from backtest_va import from_100ns
from cloud_levels import fetch_cloud_levels
from config import settings
from cvd import CvdTracker
from instruments import champion_params, lots_for_dollar_scale, price_window
from live_log import LiveDiagLog
from shadow_strategies import ShadowService, latest_live_day
from strategy_modes import (
    STRATEGY_MODE_ORDER,
    DevelopingTpoProfile,
    DevelopingVwapTracker,
    RollingFiveMinAtrTracker,
    dynamic_lots_for_atr_risk,
    get_strategy_mode,
    list_strategy_modes,
    min_atr5_ticks_for_mode,
    normalize_strategy_mode,
    pyramid_add_lots,
    risk_steps_for_mode,
    target_risk_for_mode,
)
from sweep import rth_profile_for_session as sweep_rth_profile
from sweep import timestamp_100ns
from live_tick_store import (
    RECORD_FMT,
    RECORD_SIZE,
    LiveTickStore,
    day_path,
    is_futures_market_open,
    load_ticks,
)
from topstep_live import (
    DevelopingValueArea,
    TopstepMarketHub,
    price_to_ticks,
    seed_atr_5m_from_bars,
    seed_value_area_from_bars,
    seed_value_area_from_ticks,
    ticks_to_price,
    trade_from_payload,
)


# ============================================================================
# Configuration
# ============================================================================

TOPSTEP_USERNAME = settings.topstep_username
TOPSTEP_API_KEY = settings.topstep_api_key
TOPSTEP_BASE_URL = settings.topstep_base_url
TOPSTEP_ACCOUNT_ID = settings.topstep_account_id
TOPSTEP_CONTRACT_ID = settings.topstep_contract_id
TOPSTEP_SYMBOL_SEARCH = settings.topstep_symbol_search
TOPSTEP_CONTRACT_LIVE = settings.topstep_contract_live
TOPSTEP_RTC_URL = settings.topstep_rtc_url
TOPSTEP_ENABLE_ORDERS = settings.topstep_enable_orders
ENABLE_BG_TICK_COLLECTOR = settings.enable_bg_tick_collector
logger = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")

# Champion geometry — mutated by apply_instrument_profile() / size scale
STRATEGY_MODE = "value_area"  # value_area | combine_vwap | xfa_breakout
INSTRUMENT = "mnq"
ENABLED_INSTRUMENTS: set[str] = {"mnq"}
SIZE_SCALE = 2  # slider 1–4; dollars depend on instrument ladder
BASE_LOTS = 2
BASE_RISK_DOLLARS = 120.0
STOP_RISK_DOLLARS = 240.0
TARGET_RISK_DOLLARS = 240.0
RISK_STEPS_DOLLARS: list[float] = [120.0, 240.0, 480.0, 720.0]
STOP_TICKS = 240
LOTS = settings.lots
TP1_LOTS = 1
TP1_TICKS = 160
MOVE_BE = True
OPP_PULL_TICKS = -100
NO_FRIDAY = True
ATR_MULT = 0.75
ATR_LOOKBACK_DAYS = 5
TP1_MIN_TICKS = 60
TP1_MAX_TICKS = 400
USE_POC_RUNG = False
USE_OPP_RUNG = True
RUNNER_TICKS = 0
MIN_POC_DIST = 120
ENTRY_HOUR, ENTRY_MINUTE = 10, 15
ENTRY_END = clock(15, 0)
RTH_START = clock(9, 30)
RTH_END = clock(16, 0)

TICK_CENTS = 50
COMMISSION_CENTS = 50
STOP_SLIP_TICKS = 1

# CVD entry filters (off by default — enable from UI)
CVD_SLOPE_FILTER = False
CVD_DIV_FILTER = False
CVD_SLOPE_SECS = 300  # 5-minute slope (research default)
CVD_DIV_SECS = 300

SESSIONS_DIR = Path("output/sessions")
DATASETS_DIR = Path("output/datasets")
ATR_HISTORY_PATH = Path("output/live/atr_daily.json")
ATR_MANUAL_PATH = Path("output/live/atr_manual.json")
PRIOR_SESSION_PATH = Path("output/live/prior_session.json")
STRATEGY_MODE_PATH = Path("output/live/strategy_mode.json")
# A print after this is too late to treat as the 09:30 open.
OPEN_TRUST_END = clock(9, 32)
ATR_SEED_DIR = Path("output/diag_regime")
REPLAY_SPEEDS = {"10": 10.0, "50": 50.0, "max": None}
BROKER_SYNC_INTERVAL_SEC = 5.0
SESSION_HEALTH_INTERVAL_SEC = 20.0
SESSION_RECLAIM_COOLDOWN_SEC = 15.0
BG_COLLECTOR_IDLE_POLL_SEC = 15.0
BG_COLLECTOR_FLUSH_SEC = 1.0
BG_COLLECTOR_BACKOFF_MIN_SEC = 5.0
BG_COLLECTOR_BACKOFF_MAX_SEC = 60.0


_PRIOR_SESSION_CACHE: dict[str, tuple[int, int, Optional[dict]]] = {}
_TICK_RECORD_DTYPE = np.dtype([("ts", "<i8"), ("price", "<i4"), ("vol", "<i4")])
_TRUSTED_RTH_OPEN_CHUNK_BYTES = 4096 * RECORD_SIZE
_TRUSTED_RTH_OPEN_CACHE: dict[tuple[str, str], dict] = {}


def _read_prior_session() -> Optional[dict]:
    try:
        st = PRIOR_SESSION_PATH.stat()
    except OSError:
        _PRIOR_SESSION_CACHE.pop(str(PRIOR_SESSION_PATH), None)
        return None
    key = str(PRIOR_SESSION_PATH)
    cached = _PRIOR_SESSION_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return dict(cached[2]) if cached[2] is not None else None
    try:
        raw = json.loads(PRIOR_SESSION_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        raw = None
    val = raw if isinstance(raw, dict) else None
    if len(_PRIOR_SESSION_CACHE) > 16:
        _PRIOR_SESSION_CACHE.clear()
    _PRIOR_SESSION_CACHE[key] = (st.st_mtime_ns, st.st_size, val)
    return dict(val) if val is not None else None


def _write_prior_session(payload: dict) -> None:
    PRIOR_SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRIOR_SESSION_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    _PRIOR_SESSION_CACHE.pop(str(PRIOR_SESSION_PATH), None)


def _prior_levels(raw: Optional[dict]) -> Optional[dict]:
    if not raw:
        return None
    try:
        vah = round(float(raw["vah"]), 2)
        val = round(float(raw["val"]), 2)
        high = round(float(raw["high"]), 2)
        low = round(float(raw["low"]), 2)
    except (KeyError, TypeError, ValueError):
        return None
    if min(vah, val, high, low) <= 0 or high < low or vah < val:
        return None
    return {"vah": vah, "val": val, "high": high, "low": low}


def classify_prior_open(open_px: float, levels: dict) -> str:
    """Day label from the RTH open versus the prior session's range and value."""
    if open_px > levels["high"] or open_px < levels["low"]:
        return "outside_range"
    if open_px > levels["vah"] or open_px < levels["val"]:
        return "outside_value"
    return "inside"


def previous_weekday(day):
    cursor = day - timedelta(days=1)
    while cursor.weekday() >= 5:
        cursor -= timedelta(days=1)
    return cursor


def trusted_rth_open(instrument: str, day: str) -> Optional[float]:
    """First RTH print, only if it landed in the opening two minutes.

    A later first print means the bot missed the open, so that price is not
    used as the gap reference.
    """
    try:
        day_date = date.fromisoformat(day)
    except ValueError:
        return None

    path = day_path(instrument, day)
    cache_key = (str(path), day)
    try:
        st = path.stat()
    except OSError:
        _TRUSTED_RTH_OPEN_CACHE.pop(cache_key, None)
        return None

    aligned_size = (st.st_size // RECORD_SIZE) * RECORD_SIZE
    if aligned_size < RECORD_SIZE:
        _TRUSTED_RTH_OPEN_CACHE.pop(cache_key, None)
        return None

    cached = _TRUSTED_RTH_OPEN_CACHE.get(cache_key)
    if (
        cached is not None
        and cached["ino"] == st.st_ino
        and aligned_size >= cached["scanned_bytes"]
    ):
        if cached["resolved"]:
            if st.st_mtime_ns == cached["mtime_ns"] or st.st_size > cached["last_size"]:
                cached["last_size"] = st.st_size
                cached["mtime_ns"] = st.st_mtime_ns
                return cached["value"]
        elif (
            aligned_size == cached["scanned_bytes"]
            and st.st_mtime_ns == cached["mtime_ns"]
        ):
            return None

    rth_start_100ns = timestamp_100ns(
        datetime.combine(day_date, RTH_START, tzinfo=EASTERN)
    )
    open_end_100ns = timestamp_100ns(
        datetime.combine(day_date, OPEN_TRUST_END, tzinfo=EASTERN)
    )
    day_end_100ns = timestamp_100ns(
        datetime.combine(day_date + timedelta(days=1), clock(0, 0), tzinfo=EASTERN)
    )

    try:
        with path.open("rb") as handle:
            first_rec = handle.read(RECORD_SIZE)
            if len(first_rec) < RECORD_SIZE:
                return None

            if (
                cached is not None
                and cached["first_rec"] == first_rec
                and aligned_size >= cached["scanned_bytes"]
            ):
                if cached["resolved"]:
                    cached["ino"] = st.st_ino
                    cached["last_size"] = st.st_size
                    cached["mtime_ns"] = st.st_mtime_ns
                    return cached["value"]
                offset = cached["scanned_bytes"]
            else:
                offset = 0

            handle.seek(offset)
            while offset < aligned_size:
                to_read = min(_TRUSTED_RTH_OPEN_CHUNK_BYTES, aligned_size - offset)
                buf = handle.read(to_read)
                n_rec = len(buf) // RECORD_SIZE
                if n_rec <= 0:
                    break
                usable = n_rec * RECORD_SIZE
                arr = np.frombuffer(buf, dtype=_TICK_RECORD_DTYPE, count=n_rec)
                ts_col = arr["ts"]
                in_rth = (ts_col >= rth_start_100ns) & (ts_col < day_end_100ns)
                if np.any(in_rth):
                    idx = int(np.argmax(in_rth))
                    first_ts = int(ts_col[idx])
                    value = (
                        None
                        if first_ts >= open_end_100ns
                        else round(int(arr["price"][idx]) / 4.0, 2)
                    )
                    if len(_TRUSTED_RTH_OPEN_CACHE) > 32:
                        _TRUSTED_RTH_OPEN_CACHE.clear()
                    _TRUSTED_RTH_OPEN_CACHE[cache_key] = {
                        "ino": st.st_ino,
                        "first_rec": first_rec,
                        "scanned_bytes": offset + (idx + 1) * RECORD_SIZE,
                        "last_size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                        "resolved": True,
                        "value": value,
                    }
                    return value
                offset += usable

            if len(_TRUSTED_RTH_OPEN_CACHE) > 32:
                _TRUSTED_RTH_OPEN_CACHE.clear()
            _TRUSTED_RTH_OPEN_CACHE[cache_key] = {
                "ino": st.st_ino,
                "first_rec": first_rec,
                "scanned_bytes": offset,
                "last_size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "resolved": False,
                "value": None,
            }
            return None
    except OSError:
        return None


def prior_day_status(
    today: str,
    instrument: str,
    engine_open: Optional[float] = None,
) -> dict:
    """Levels describe the prior session. They do not apply on the day they were saved."""
    raw = _read_prior_session() or {}
    levels = _prior_levels(raw)
    session_date = raw.get("session_date") if isinstance(raw.get("session_date"), str) else None
    source = raw.get("source") if isinstance(raw.get("source"), str) else None
    view = {
        "session_date": session_date,
        "source": source,
        "vah": None if levels is None else levels["vah"],
        "val": None if levels is None else levels["val"],
        "high": None if levels is None else levels["high"],
        "low": None if levels is None else levels["low"],
        "open": None,
        "gap": "unset",
    }
    if levels is None or not session_date:
        return view
    if session_date >= today:
        view["gap"] = "saved_for_next"
        return view
    open_px = trusted_rth_open(instrument, today)
    if open_px is None and engine_open is not None:
        open_px = round(float(engine_open), 2)
    view["open"] = open_px
    if open_px is None:
        view["gap"] = "waiting_open"
        return view
    view["gap"] = classify_prior_open(open_px, levels)
    return view


def _load_saved_strategy_mode() -> tuple[str, Optional[int]]:
    if not STRATEGY_MODE_PATH.exists():
        return "value_area", None
    try:
        raw = json.loads(STRATEGY_MODE_PATH.read_text(encoding="utf-8"))
        mode = normalize_strategy_mode(raw.get("strategy_mode"))
        scale = raw.get("size_scale")
        return mode, (int(scale) if scale is not None else None)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return "value_area", None


def _save_strategy_mode(mode: str, size_scale: int) -> None:
    try:
        STRATEGY_MODE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STRATEGY_MODE_PATH.write_text(
            json.dumps(
                {"strategy_mode": mode, "size_scale": int(size_scale)},
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def _today_eastern_str() -> str:
    return datetime.now(EASTERN).date().isoformat()


def _read_history_atr_ticks() -> tuple[Optional[int], int]:
    """Read rolling N-day mean 15m ATR ticks from atr_daily.json."""
    try:
        if ATR_HISTORY_PATH.exists():
            raw = json.loads(ATR_HISTORY_PATH.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else []
            vals = [
                int(x["atr_ticks"])
                for x in items
                if isinstance(x, dict) and int(x.get("atr_ticks") or 0) > 0
            ]
            if len(vals) >= ATR_LOOKBACK_DAYS and ATR_LOOKBACK_DAYS > 0:
                recent = vals[-ATR_LOOKBACK_DAYS:]
                return int(round(sum(recent) / len(recent))), len(vals)
            return None, len(vals)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None, 0


def _read_manual_atr_entry(
    today: Optional[str] = None,
) -> tuple[Optional[float], Optional[str]]:
    """Read manual ATR override only if it was set for the given Eastern day."""
    cur_day = today or _today_eastern_str()
    try:
        if ATR_MANUAL_PATH.exists():
            raw = json.loads(ATR_MANUAL_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None, None
            val = raw.get("atr_pts")
            saved_day = raw.get("date")
            if (
                val is not None
                and float(val) > 0
                and isinstance(saved_day, str)
                and saved_day == cur_day
            ):
                return float(val), saved_day
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None, None


def _write_manual_atr_entry(
    atr_pts: Optional[float], today: Optional[str] = None
) -> Optional[str]:
    """Persist same-day manual ATR override (or clear it)."""
    saved_day = (today or _today_eastern_str()) if atr_pts is not None else None
    ATR_MANUAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ATR_MANUAL_PATH.write_text(
        json.dumps({"atr_pts": atr_pts, "date": saved_day}, indent=2),
        encoding="utf-8",
    )
    return saved_day


def _peek_reference_atr_ticks() -> Optional[int]:
    """Read active 5d ATR ticks for UI lot-preview (atr_daily.json overrides manual)."""
    hist_ticks, _ = _read_history_atr_ticks()
    if hist_ticks is not None:
        return hist_ticks
    manual_pts, _ = _read_manual_atr_entry()
    if manual_pts is not None:
        return int(round(float(manual_pts) * 4.0))
    return None


def _apply_size_scale(scale: int) -> None:
    """Map slider 1–4 onto the active strategy mode & instrument dollar ladder → lots."""
    global SIZE_SCALE, LOTS, TP1_LOTS, BASE_LOTS
    global BASE_RISK_DOLLARS, STOP_RISK_DOLLARS, TARGET_RISK_DOLLARS
    global RISK_STEPS_DOLLARS
    scale = max(1, min(4, int(scale)))
    SIZE_SCALE = scale

    if STRATEGY_MODE == "value_area":
        sizing = lots_for_dollar_scale(
            INSTRUMENT, scale, stop_pts=STOP_TICKS / 4.0
        )
        LOTS = int(sizing["lots"])
        TP1_LOTS = int(sizing["tp1_lots"])
        base_sizing = lots_for_dollar_scale(
            INSTRUMENT, 1, stop_pts=STOP_TICKS / 4.0
        )
        BASE_LOTS = int(base_sizing["lots"])
        BASE_RISK_DOLLARS = float(sizing["base_risk_dollars"])
        TARGET_RISK_DOLLARS = float(sizing["target_risk_dollars"])
        STOP_RISK_DOLLARS = float(sizing["stop_risk_dollars"])
        RISK_STEPS_DOLLARS = [float(x) for x in sizing["risk_steps_dollars"]]
        return

    steps = risk_steps_for_mode(STRATEGY_MODE, INSTRUMENT)
    target = target_risk_for_mode(STRATEGY_MODE, INSTRUMENT, scale)
    atr_ticks = _peek_reference_atr_ticks()
    cfg = get_strategy_mode(STRATEGY_MODE)
    dyn = dynamic_lots_for_atr_risk(
        INSTRUMENT,
        target,
        atr_ticks,
        stop_atr_mult=float(cfg.get("stop_atr_mult", 1.0)),
    )
    LOTS = int(dyn["lots"])
    TP1_LOTS = LOTS
    BASE_LOTS = 1
    BASE_RISK_DOLLARS = float(steps[0])
    TARGET_RISK_DOLLARS = float(target)
    STOP_RISK_DOLLARS = float(dyn["actual_risk_dollars"])
    RISK_STEPS_DOLLARS = [float(x) for x in steps]


def apply_strategy_mode(
    strategy_mode: str,
    *,
    size_scale: Optional[int] = None,
    persist: bool = True,
) -> dict:
    """Switch active strategy mode (value_area | combine_vwap | xfa_breakout)."""
    global STRATEGY_MODE
    key = normalize_strategy_mode(strategy_mode)
    cfg = get_strategy_mode(key)
    STRATEGY_MODE = key
    next_scale = (
        int(size_scale)
        if size_scale is not None
        else int(cfg["default_size_scale"])
    )
    _apply_size_scale(next_scale)
    if persist:
        _save_strategy_mode(STRATEGY_MODE, SIZE_SCALE)
    return instrument_status()


def apply_instrument_profile(
    instrument: str,
    *,
    enabled: Optional[list[str]] = None,
    size_scale: Optional[int] = None,
) -> dict:
    """Load dollar-matched champion rules for MNQ or MES into module globals."""
    global INSTRUMENT, STOP_TICKS, TP1_TICKS, MOVE_BE, OPP_PULL_TICKS
    global NO_FRIDAY, ATR_MULT, ATR_LOOKBACK_DAYS, TP1_MIN_TICKS, TP1_MAX_TICKS
    global MIN_POC_DIST, TICK_CENTS, TOPSTEP_SYMBOL_SEARCH, ENABLED_INSTRUMENTS

    key = (instrument or "mnq").strip().lower()
    if key not in ("mnq", "mes"):
        raise KeyError(f"Unknown instrument {instrument!r}")
    if enabled is not None:
        en = {e.strip().lower() for e in enabled if e}
        en = {e for e in en if e in ("mnq", "mes")}
        if not en:
            raise ValueError("At least one of MNQ/MES must be enabled")
        ENABLED_INSTRUMENTS = en
    elif key not in ENABLED_INSTRUMENTS:
        # Active switch without an explicit enable list → exclusive to that symbol
        ENABLED_INSTRUMENTS = {key}
    if key not in ENABLED_INSTRUMENTS:
        raise ValueError(
            f"{key.upper()} is not enabled; enable it or pick an enabled instrument"
        )

    p = champion_params(key)
    INSTRUMENT = key
    STOP_TICKS = int(p["stop_ticks"])
    TP1_TICKS = int(p["tp1_ticks"])
    MOVE_BE = bool(p["move_be"])
    OPP_PULL_TICKS = int(p["opp_pull_ticks"])
    NO_FRIDAY = bool(p["no_friday"])
    ATR_MULT = float(p["atr_mult"])
    ATR_LOOKBACK_DAYS = int(p["atr_lookback_days"])
    TP1_MIN_TICKS = int(p["tp1_min_ticks"])
    TP1_MAX_TICKS = int(p["tp1_max_ticks"])
    MIN_POC_DIST = int(p["min_poc_dist"])
    TICK_CENTS = int(p["tick_cents"])
    if size_scale is not None:
        _apply_size_scale(size_scale)
    else:
        _apply_size_scale(SIZE_SCALE)
    # Only override symbol search when not pinned to a specific contract id
    if not TOPSTEP_CONTRACT_ID:
        TOPSTEP_SYMBOL_SEARCH = p["symbol_search"]
    return instrument_status()


def instrument_status(atr_ticks: Optional[int] = None) -> dict:
    mode_cfg = get_strategy_mode(STRATEGY_MODE)
    point_value = TICK_CENTS * 4 / 100.0
    ref_atr = atr_ticks if atr_ticks is not None else _peek_reference_atr_ticks()

    if STRATEGY_MODE == "combine_vwap":
        dyn = dynamic_lots_for_atr_risk(
            INSTRUMENT,
            TARGET_RISK_DOLLARS,
            ref_atr,
            stop_atr_mult=float(mode_cfg.get("stop_atr_mult", 1.0)),
        )
        lots = int(dyn["lots"])
        tp1_lots = lots
        runner_lots = 0
        stop_ticks = int(dyn["stop_ticks"])
        stop_pts = float(dyn["stop_pts"])
        stop_risk_dollars = float(dyn["actual_risk_dollars"])
        push_pts = 0.0
        strategy_name = (
            f"{INSTRUMENT.upper()} · Combine VWAP ±1.5σ · 1.0× ATR stop · "
            f"1.5× ATR TP · $1,450 day cap"
        )
        rules = {
            "setup": "Combine VWAP: trade-through breakout across RTH VWAP ± 1.5σ (band ≥ 0.4× ATR5)",
            "tp1": "1.5 × prior 5d 15m ATR(14) fixed target (1-leg)",
            "runner": "None (1-leg fixed 1.5R target)",
            "stop": f"1.0 × ATR5 (~{stop_pts:g} pt · ${stop_risk_dollars:.0f} total risk · {lots} lots)",
            "breakeven": "Off (fixed 1.5R exit)",
            "friday": "Allowed",
            "session": "Entries 10:15–15:00 ET · max 2 trades/day · flatten @ +$1,450 or 16:00 ET",
        }
    elif STRATEGY_MODE == "xfa_breakout":
        dyn = dynamic_lots_for_atr_risk(
            INSTRUMENT,
            TARGET_RISK_DOLLARS,
            ref_atr,
            stop_atr_mult=float(mode_cfg.get("stop_atr_mult", 1.0)),
        )
        lots = int(dyn["lots"])
        tp1_lots = lots
        runner_lots = 0
        stop_ticks = int(dyn["stop_ticks"])
        stop_pts = float(dyn["stop_pts"])
        stop_risk_dollars = float(dyn["actual_risk_dollars"])
        push_pts = 0.0
        add_lots = pyramid_add_lots(lots, float(mode_cfg.get("pyramid_size_frac", 0.5)))
        strategy_name = (
            f"{INSTRUMENT.upper()} · XFA Breakout · 30m TPO + VWAP slope · "
            f"VWAP trail + 0.5× pyramid @ +1.5R"
        )
        rules = {
            "setup": "XFA Breakout: arm on 30m TPO POC cross, break TPO VAH (long) / VAL (short) aligned with RTH VWAP + 15m slope",
            "tp1": "Uncapped — BE + developing VWAP trailing stop after +1.0R to 16:00 ET",
            "runner": (
                f"House-money pyramid: +{add_lots} lots (≤0.5×) at +1.5R before 14:00 ET, stop → +0.5R (≥0R floor)"
                if add_lots > 0
                else "Pyramid skipped on 1-lot base (requires ≥2 lots for ≥0R house-money floor)"
            ),
            "stop": f"1.0 × ATR5 (~{stop_pts:g} pt · ${stop_risk_dollars:.0f} base risk · {lots} lots)",
            "breakeven": "BE + VWAP trail at +1.0R",
            "friday": "Allowed",
            "session": "Entries & adds 10:15–14:00 ET · max 2 trades/day · flatten by 16:00 ET",
        }
    else:
        lots = LOTS
        tp1_lots = TP1_LOTS
        runner_lots = max(0, LOTS - TP1_LOTS)
        stop_ticks = STOP_TICKS
        stop_pts = STOP_TICKS / 4.0
        stop_risk_dollars = STOP_RISK_DOLLARS
        push_pts = abs(OPP_PULL_TICKS) / 4.0
        push_label = (
            "no runner push"
            if OPP_PULL_TICKS == 0
            else f"runner +{push_pts:g}pt beyond opp VA"
        )
        parts = [
            f"ATR{ATR_LOOKBACK_DAYS}×{ATR_MULT:g}",
            "BE@TP1" if MOVE_BE else "no BE",
            push_label,
            "no Friday" if NO_FRIDAY else "Fridays on",
        ]
        strategy_name = f"{INSTRUMENT.upper()} · {' · '.join(parts)}"
        rules = {
            "setup": "Value-area: arm on POC cross, enter VAH short / VAL long; disarm if price leaves VA without a fill (no reclaim retest)",
            "tp1": (
                f"{ATR_MULT:g} × mean prior {ATR_LOOKBACK_DAYS}d "
                f"ATR(14) on 15m RTH"
            ),
            "runner": push_label,
            "stop": f"{stop_pts:g} pt (${stop_pts * point_value:.0f}/lot)",
            "breakeven": "Move stop to entry after TP1" if MOVE_BE else "Off",
            "friday": "No new entries" if NO_FRIDAY else "Allowed",
            "session": "Entries 10:15–15:00 ET · flatten by 16:00 ET",
        }

    return {
        "strategy_mode": STRATEGY_MODE,
        "strategy_mode_label": mode_cfg["label"],
        "available_modes": list_strategy_modes(INSTRUMENT),
        "daily_profit_cap_dollars": mode_cfg["daily_profit_cap_dollars"],
        "max_daily_trades": int(mode_cfg["max_daily_trades"]),
        "uses_cvd": bool(mode_cfg["uses_cvd"]),
        "uses_dynamic_atr_sizing": bool(mode_cfg["uses_dynamic_atr_sizing"]),
        "min_atr5_pts": min_atr5_ticks_for_mode(STRATEGY_MODE, INSTRUMENT) / 4.0,
        "instrument": INSTRUMENT,
        "enabled": sorted(ENABLED_INSTRUMENTS),
        "both_enabled": ENABLED_INSTRUMENTS >= {"mnq", "mes"},
        "symbol_search": TOPSTEP_SYMBOL_SEARCH,
        "strategy_name": strategy_name,
        "strategy_rules": rules,
        "stop_ticks": stop_ticks,
        "stop_pts": stop_pts,
        "tp1_fallback_pts": TP1_TICKS / 4.0,
        "opp_pull_ticks": OPP_PULL_TICKS,
        "push_pts": push_pts,
        "min_poc_pts": MIN_POC_DIST / 4.0,
        "tick_cents": TICK_CENTS,
        "tick_value": TICK_CENTS / 100.0,
        "point_value": point_value,
        "move_be": MOVE_BE if STRATEGY_MODE == "value_area" else (STRATEGY_MODE == "xfa_breakout"),
        "no_friday": bool(mode_cfg["no_friday"]) if STRATEGY_MODE != "value_area" else NO_FRIDAY,
        "atr_mult": ATR_MULT,
        "atr_lookback_days": ATR_LOOKBACK_DAYS,
        "tp1_min_pts": TP1_MIN_TICKS / 4.0,
        "tp1_max_pts": TP1_MAX_TICKS / 4.0,
        "size_scale": SIZE_SCALE,
        "base_risk_dollars": BASE_RISK_DOLLARS,
        "target_risk_dollars": TARGET_RISK_DOLLARS,
        "stop_risk_dollars": stop_risk_dollars,
        "risk_steps_dollars": list(RISK_STEPS_DOLLARS),
        "base_lots": BASE_LOTS,
        "lots": lots,
        "tp1_lots": tp1_lots,
        "runner_lots": runner_lots,
    }


# Apply env/default instrument & persisted strategy mode at import
_saved_mode, _saved_scale = _load_saved_strategy_mode()
STRATEGY_MODE = _saved_mode
apply_instrument_profile(
    getattr(settings, "instrument", "mnq") or "mnq",
    size_scale=_saved_scale,
)


# ============================================================================
# Data Models
# ============================================================================

class TopstepAuthError(RuntimeError):
    """Raised when TopstepX returns 401/403 or an invalid/expired token."""


class RunnerTPRequest(BaseModel):
    price: float


class AtrLookbackRequest(BaseModel):
    """Manual 5-day mean ATR in points (ATR(14) on 15m RTH). null clears."""
    atr_pts: Optional[float] = None


class PriorSessionRequest(BaseModel):
    """Yesterday's RTH value area and high/low, in points. clear wipes the file."""
    vah: Optional[float] = None
    val: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    clear: bool = False


class EntriesPausedRequest(BaseModel):
    """Block new entries while the session keeps running."""
    paused: bool


class CvdFilterRequest(BaseModel):
    """Toggle CVD slope / divergence entry filters (5m default lookbacks)."""
    slope_filter: Optional[bool] = None
    div_filter: Optional[bool] = None
    slope_secs: Optional[int] = None
    div_secs: Optional[int] = None


class InstrumentRequest(BaseModel):
    instrument: str  # mnq | mes — active geometry / contract
    enabled: Optional[list[str]] = None  # subset of mnq, mes
    size_scale: Optional[int] = None  # 1–4× base 2-lot risk


class StrategyModeRequest(BaseModel):
    strategy_mode: str  # value_area | combine_vwap | xfa_breakout
    size_scale: Optional[int] = None


class StartStrategyRequest(BaseModel):
    """Start test, replay, or live. Defaults match the dashboard live button."""
    mode: str = "live"
    session_date: Optional[str] = None
    speed: Union[str, float] = 50
    strategy_mode: Optional[str] = None


class State(Enum):
    FLAT = "flat"
    ARMED_SHORT = "armed_short"  # Below VAH, waiting for cross up through VAH
    ARMED_LONG = "armed_long"    # Above VAL, waiting for cross down through VAL
    IN_POSITION = "in_position"


@dataclass
class Profile:
    poc: int = 0
    vah: int = 0
    val: int = 0
    timestamp: Optional[datetime] = None


@dataclass
class Leg:
    open: bool = False
    target: int = 0
    stop: int = 0
    kind: str = ""  # "tp1", "opp", "vwap_tp", "trail", "pyramid"
    qty: int = 1  # contracts on this leg (scales with SIZE_SCALE)
    entry_price: Optional[int] = None  # defaults to Position.entry_price
    filled_price: Optional[int] = None
    filled_time: Optional[datetime] = None


@dataclass
class Position:
    direction: int = 0          # 1 = long, -1 = short
    entry_price: int = 0
    entry_time: Optional[datetime] = None
    legs: list = None
    gross_pnl_cents: int = 0
    total_lots_entered: int = 0
    stop_ticks: int = 0
    best_price: int = 0
    be_armed: bool = False
    vwap_trail_armed: bool = False
    pyramid_done: bool = False
    base_qty: int = 0
    last_broker_stop: Optional[int] = None

    def __post_init__(self):
        if self.legs is None:
            self.legs = [Leg(), Leg()]


@dataclass
class TradeSummary:
    date: str = ""
    entry_time: str = ""
    exit_time: str = ""
    direction: str = ""
    entry_price: float = 0.0
    gross_pnl: float = 0.0
    commission: float = 0.0
    net_pnl: float = 0.0
    exit_reasons: list = None

    def __post_init__(self):
        if self.exit_reasons is None:
            self.exit_reasons = []


# ============================================================================
# Strategy Engine
# ============================================================================

class KTwoLot60Engine:
    """Real-time strategy engine for K_two_lot_60."""

    def __init__(
        self,
        diag: Optional[LiveDiagLog] = None,
        strategy_mode: Optional[str] = None,
    ):
        self.strategy_mode = normalize_strategy_mode(
            strategy_mode or STRATEGY_MODE
        )
        self.state = State.FLAT
        self.profile = Profile()
        self.vwap = DevelopingVwapTracker()
        self.tpo = DevelopingTpoProfile()
        self.atr_5m = RollingFiveMinAtrTracker()
        self.position: Optional[Position] = None
        self.origin = 0           # 1 = above POC, -1 = below POC
        self.prev_price: Optional[int] = None
        self.mark_price: Optional[int] = None
        self.diag = diag

        # Session state
        self.session_date: Optional[str] = None
        self.entry_window_open = False
        self.rth_active = False
        self.friday_blocked = False
        self._was_inside_vwap = False
        self._cooldown_until: Optional[datetime] = None
        self._daily_profit_cap_hit = False
        self._entry_stop_ticks: Optional[int] = None

        # Statistics
        self.daily_trades: list[TradeSummary] = []
        self.total_commission_cents = 0
        self.daily_realized_cents = 0
        self.equity_peak_cents = 0
        self.max_drawdown_cents = 0
        # Live mode clears this until today's VA has been seeded from history
        self.entries_enabled = True
        # Manual pause: still arm, log, and manage open trades; do not enter.
        self.entries_paused = False

        # Champion extras: ATR lookback TP1, BE, runner push
        self._entry_tp1_ticks: Optional[int] = None
        self.cvd = CvdTracker()
        self._cvd_bid: Optional[int] = None
        self._cvd_ask: Optional[int] = None
        self._manual_atr_pts: Optional[float] = None
        self._manual_atr_date: Optional[str] = None
        self._atr_history: list[dict] = []
        self._atr_bar_key: Optional[tuple] = None
        self._atr_bar: Optional[list[int]] = None  # [high, low, close]
        self._atr_trs: list[float] = []
        self._atr_wilder: Optional[float] = None
        self._atr_prev_close: Optional[int] = None
        self._atr_samples_today: list[int] = []
        self._atr_sample_date: Optional[str] = None
        self._rth_high: Optional[int] = None
        self._rth_low: Optional[int] = None
        self._rth_open: Optional[int] = None
        self._prior_saved_date: Optional[str] = None
        self._load_atr_history()
        self._load_manual_atr()

    def _px(self, ticks: Optional[int]) -> Optional[float]:
        return None if ticks is None else ticks / 4.0

    def update_profile(self, poc: int, vah: int, val: int, ts: datetime):
        """Update value area profile from external source."""
        self.profile = Profile(poc=poc, vah=vah, val=val, timestamp=ts)

    def set_bbo(self, bid_ticks: Optional[int], ask_ticks: Optional[int]) -> None:
        """Cache Topstep best bid/ask for Lee-Ready CVD classification."""
        if bid_ticks is not None and bid_ticks > 0:
            self._cvd_bid = int(bid_ticks)
            self.cvd.set_bbo(self._cvd_bid, None)
        if ask_ticks is not None and ask_ticks > 0:
            self._cvd_ask = int(ask_ticks)
            self.cvd.set_bbo(None, self._cvd_ask)

    def on_tick(
        self,
        price: int,
        ts: datetime,
        is_rth: bool,
        *,
        volume: int = 1,
    ) -> list[dict]:
        """Process a single tick. Returns list of actions to execute."""
        actions = []
        self.mark_price = price

        # Update session timing
        self._update_session_state(ts, is_rth)
        if is_rth:
            self._note_rth_range(price, ts)
        self._update_atr_bars(price, ts, is_rth)
        self.atr_5m.add_tick(price, ts)
        if is_rth and volume > 0:
            self.cvd.add(
                price,
                int(volume),
                timestamp_100ns(ts),
                bid_ticks=self._cvd_bid,
                ask_ticks=self._cvd_ask,
            )

        if not is_rth:
            # Force close any position at RTH end
            if self.position and self.position.direction != 0:
                actions.extend(self._close_all("session_close", price, ts))
            self.prev_price = price
            self._mark_equity(self._unrealized_cents())
            return actions

        # Snapshot prior-tick VWAP & TPO before folding this tick (causal, zero lookahead)
        prev_vwap_ticks = self.vwap.vwap_ticks
        prev_vwap_std = self.vwap.std_ticks
        prev_vwap_slope = self.vwap.slope
        prev_tpo_poc = self.tpo.poc
        prev_tpo_vah = self.tpo.vah
        prev_tpo_val = self.tpo.val

        self.vwap.add_tick(price, max(1, int(volume)), ts)
        self.tpo.add_tick(price, ts)

        if self.strategy_mode == "combine_vwap":
            return self._on_tick_combine_vwap(
                price, ts, prev_vwap_ticks, prev_vwap_std
            )
        if self.strategy_mode == "xfa_breakout":
            return self._on_tick_xfa_breakout(
                price,
                ts,
                prev_vwap_ticks,
                prev_vwap_slope,
                prev_tpo_poc,
                prev_tpo_vah,
                prev_tpo_val,
            )

        # Update crossing state (Value Area mode)
        self._update_crossing_state(price, ts)

        # Check for exits first
        if self.position and self.position.direction != 0:
            exit_actions = self._check_exits(price, ts)
            if exit_actions:
                actions.extend(exit_actions)
                if self.state == State.FLAT:
                    self.prev_price = price
                    self._mark_equity(self._unrealized_cents())
                    return actions  # Position closed

        # Check for entry (must already be armed from a POC cross)
        if (
            self.state in (State.ARMED_SHORT, State.ARMED_LONG)
            and not self.position
        ):
            if not self.entries_enabled:
                # Only note when a trigger cross actually happens
                self._check_entry(price, ts, log_only_block="entries_disabled")
            elif self.entries_paused:
                self._check_entry(price, ts, log_only_block="entries_paused")
            elif self.friday_blocked:
                self._check_entry(price, ts, log_only_block="friday_blocked")
            elif not self.entry_window_open:
                self._check_entry(
                    price, ts, log_only_block="outside_entry_window"
                )
            elif self._effective_tp1_ticks() is None:
                self._check_entry(price, ts, log_only_block="atr_not_warm")
            else:
                entry_action = self._check_entry(price, ts)
                if entry_action:
                    actions.append(entry_action)

        # Stale outside-VA: left through VAL/VAH without filling → disarm.
        # Reclaim→retest is skipped; next arm requires a fresh POC cross.
        if not self.position and self.profile.vah and self.profile.val:
            if self.state == State.ARMED_LONG and price <= self.profile.val:
                if self.diag:
                    self.diag.state_change(
                        State.FLAT.value,
                        ts=ts,
                        price=self._px(price),
                        reason="stale_outside_val",
                        val=self._px(self.profile.val),
                    )
                self.state = State.FLAT
            elif self.state == State.ARMED_SHORT and price >= self.profile.vah:
                if self.diag:
                    self.diag.state_change(
                        State.FLAT.value,
                        ts=ts,
                        price=self._px(price),
                        reason="stale_outside_vah",
                        vah=self._px(self.profile.vah),
                    )
                self.state = State.FLAT

        self.prev_price = price
        self._mark_equity(self._unrealized_cents())
        return actions

    def _update_session_state(self, ts: datetime, is_rth: bool):
        """Update entry window and RTH state."""
        was_rth = self.rth_active
        self.rth_active = is_rth

        ts_et = ts.astimezone(EASTERN)
        t = ts_et.time()
        date = ts_et.date().isoformat()

        if date != self.session_date:
            prev_session = self.session_date
            if prev_session:
                self._finalize_day_atr(prev_session)
            self.session_date = date
            # None → today is the first tick (or post-seed bind), not a day
            # boundary. Resetting here wiped live-seeded VWAP/TPO and left
            # Combine/XFA with a few-seconds band width after every restart.
            if prev_session is not None:
                self._rth_high = None
                self._rth_low = None
                self._rth_open = None
                self.daily_trades = []
                self.daily_realized_cents = 0
                self.equity_peak_cents = 0
                self.max_drawdown_cents = 0
                self.total_commission_cents = 0
                self._reset_atr_intraday(date)
                self.cvd.reset()
                self.vwap.reset()
                self.tpo.reset()
                self._was_inside_vwap = False
                self._cooldown_until = None
                self._daily_profit_cap_hit = False
                if not self.position:
                    self.state = State.FLAT
                    self.origin = 0
                    self.prev_price = None
                    self.mark_price = None

        # Persist today's ATR once RTH ends (bot may stop before midnight)
        if was_rth and not is_rth and self.session_date:
            self._finalize_day_atr(self.session_date)

        mode_cfg = get_strategy_mode(self.strategy_mode)
        if self.strategy_mode == "value_area":
            entry_start = clock(ENTRY_HOUR, ENTRY_MINUTE)
            entry_end = ENTRY_END
            block_fri = NO_FRIDAY
        else:
            eh, em = mode_cfg["entry_start"]
            xh, xm = mode_cfg["entry_end"]
            entry_start = clock(eh, em)
            entry_end = clock(xh, xm)
            block_fri = bool(mode_cfg["no_friday"])
        self.friday_blocked = block_fri and ts_et.weekday() == 4
        self.entry_window_open = (
            entry_start <= t < entry_end and not self.friday_blocked
        )
        if self.diag:
            self.diag.entry_window(
                self.entry_window_open,
                ts=ts,
                time_et=t.isoformat(timespec="seconds"),
                friday_blocked=self.friday_blocked,
            )

    def _load_atr_history(self):
        """Seed prior-day ATR ticks from diag CSVs + live persistence."""
        by_date: dict[str, int] = {}
        if ATR_SEED_DIR.exists():
            for path in sorted(ATR_SEED_DIR.glob("atr_tick_*.csv")):
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                lines = text.strip().splitlines()
                if len(lines) < 2:
                    continue
                header = [h.strip() for h in lines[0].split(",")]
                try:
                    day_i = header.index("day")
                    atr_i = header.index("atr_mean_pts")
                except ValueError:
                    continue
                for line in lines[1:]:
                    parts = line.split(",")
                    if len(parts) <= max(day_i, atr_i):
                        continue
                    day = parts[day_i].strip()
                    try:
                        pts = float(parts[atr_i])
                    except ValueError:
                        continue
                    by_date[day] = int(round(pts * 4.0))
        if ATR_HISTORY_PATH.exists():
            try:
                raw = json.loads(ATR_HISTORY_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for row in raw:
                        day = str(row.get("date") or "")
                        ticks = row.get("atr_ticks")
                        if day and ticks is not None:
                            by_date[day] = int(ticks)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        self._atr_history = [
            {"date": d, "atr_ticks": by_date[d]} for d in sorted(by_date)
        ]

    def _save_atr_history(self):
        ATR_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ATR_HISTORY_PATH.write_text(
            json.dumps(self._atr_history, indent=2),
            encoding="utf-8",
        )

    def _reset_atr_intraday(self, date: str):
        self._atr_bar_key = None
        self._atr_bar = None
        self._atr_trs = []
        self._atr_wilder = None
        self._atr_prev_close = None
        self._atr_samples_today = []
        self._atr_sample_date = date

    def _finalize_day_atr(self, date: str):
        """Append today's mean warm ATR once the session is done."""
        if not self._atr_samples_today:
            return
        if any(row["date"] == date for row in self._atr_history):
            return
        mean_ticks = int(
            round(float(np.mean(np.asarray(self._atr_samples_today))))
        )
        if mean_ticks <= 0:
            return
        self._atr_history.append({"date": date, "atr_ticks": mean_ticks})
        self._save_atr_history()
        if self.diag:
            self.diag.info(
                "atr_day_finalized",
                date=date,
                atr_ticks=mean_ticks,
                atr_pts=mean_ticks / 4.0,
                samples=len(self._atr_samples_today),
            )

    def _close_atr_bar(self):
        """Complete the current 15m bar and update Wilder ATR samples."""
        if not self._atr_bar:
            return
        h, l, c = self._atr_bar
        if self._atr_prev_close is None:
            tr = float(h - l)
        else:
            pc = self._atr_prev_close
            tr = float(max(h - l, abs(h - pc), abs(l - pc)))
        self._atr_trs.append(tr)
        length = 14
        if len(self._atr_trs) < length:
            atr_val = 0
        elif len(self._atr_trs) == length:
            self._atr_wilder = sum(self._atr_trs) / float(length)
            atr_val = int(round(self._atr_wilder))
        else:
            self._atr_wilder = (
                self._atr_wilder * (length - 1) + tr
            ) / float(length)
            atr_val = int(round(self._atr_wilder))
        self._atr_prev_close = c
        if atr_val > 0:
            self._atr_samples_today.append(atr_val)

    def _update_atr_bars(self, price: int, ts: datetime, is_rth: bool):
        """Accumulate RTH 15m bars for the next day's ATR lookback."""
        if ATR_MULT <= 0 or ATR_LOOKBACK_DAYS <= 0:
            return
        ts_et = ts.astimezone(EASTERN)
        date = ts_et.date().isoformat()
        if self._atr_sample_date != date:
            self._reset_atr_intraday(date)
        if not is_rth:
            if self._atr_bar is not None:
                self._close_atr_bar()
                self._atr_bar = None
                self._atr_bar_key = None
            return
        minutes = ts_et.hour * 60 + ts_et.minute
        floored = (minutes // 15) * 15
        key = (date, floored)
        if key != self._atr_bar_key:
            if self._atr_bar is not None:
                self._close_atr_bar()
            self._atr_bar_key = key
            self._atr_bar = [price, price, price]
        else:
            bar = self._atr_bar
            if price > bar[0]:
                bar[0] = price
            if price < bar[1]:
                bar[1] = price
            bar[2] = price

    def _note_rth_range(self, price: int, ts: datetime) -> None:
        if self._rth_high is None or price > self._rth_high:
            self._rth_high = price
        if self._rth_low is None or price < self._rth_low:
            self._rth_low = price
        if self._rth_open is None and ts.astimezone(EASTERN).time() < OPEN_TRUST_END:
            self._rth_open = price

    def store_closed_session(self, session_date: str) -> bool:
        """Write this RTH session's value area and range for the next day."""
        if self._prior_saved_date == session_date:
            return False
        if self._rth_high is None or self._rth_low is None:
            return False
        if not self.profile.vah or not self.profile.val:
            return False
        levels = _prior_levels({
            "vah": self.profile.vah / 4.0,
            "val": self.profile.val / 4.0,
            "high": self._rth_high / 4.0,
            "low": self._rth_low / 4.0,
        })
        if levels is None:
            return False
        _write_prior_session({
            "session_date": session_date,
            "source": "close",
            **levels,
        })
        self._prior_saved_date = session_date
        if self.diag:
            self.diag.info(
                "prior_session_saved",
                session_date=session_date,
                vah=levels["vah"],
                val=levels["val"],
                high=levels["high"],
                low=levels["low"],
            )
        return True

    def _prior_day_view(self) -> dict:
        today = self.session_date or datetime.now(EASTERN).date().isoformat()
        engine_open = None
        if self._rth_open is not None:
            engine_open = self._rth_open / 4.0
        return prior_day_status(today, INSTRUMENT, engine_open)

    def _load_manual_atr(self):
        pts, saved_day = _read_manual_atr_entry()
        self._manual_atr_pts = pts
        self._manual_atr_date = saved_day

    def _save_manual_atr(self):
        self._manual_atr_date = _write_manual_atr_entry(
            self._manual_atr_pts, self._manual_atr_date
        )

    def _active_manual_atr_pts(self, today: Optional[str] = None) -> Optional[float]:
        """Manual ATR applies only on the Eastern date it was set."""
        if self._manual_atr_pts is None or not self._manual_atr_date:
            return None
        cur_day = today or self.session_date or _today_eastern_str()
        if self._manual_atr_date != cur_day:
            return None
        return self._manual_atr_pts

    def set_manual_atr_pts(self, atr_pts: Optional[float]) -> dict:
        """Set/clear same-day manual 5-day mean ATR in points (ATR(14) on 15m RTH).

        atr_daily.json history takes precedence whenever enough sessions exist.
        """
        if atr_pts is None:
            self._manual_atr_pts = None
            self._manual_atr_date = None
        else:
            pts = float(atr_pts)
            if pts <= 0:
                raise ValueError("atr_pts must be > 0")
            self._manual_atr_pts = pts
            self._manual_atr_date = _today_eastern_str()
        self._save_manual_atr()
        hist_ticks = self._history_atr_ticks()
        look_ticks = self._lookback_atr_ticks()
        active_manual = self._active_manual_atr_pts()
        tp1 = self._effective_tp1_ticks()
        return {
            "atr_pts": active_manual,
            "manual_pts": active_manual,
            "manual_date": self._manual_atr_date if active_manual is not None else None,
            "history_pts": None if hist_ticks is None else hist_ticks / 4.0,
            "history_days": len(self._atr_history),
            "lookback_pts": None if look_ticks is None else look_ticks / 4.0,
            "overridden_by_history": bool(
                active_manual is not None and hist_ticks is not None
            ),
            "tp1_ticks": tp1,
            "tp1_pts": None if tp1 is None else tp1 / 4.0,
            "source": self._atr_source(),
            "warm": look_ticks is not None,
        }

    def _history_atr_ticks(self) -> Optional[int]:
        """Mean of prior N session ATRs in ticks (from atr_daily.json)."""
        if ATR_MULT <= 0 or ATR_LOOKBACK_DAYS <= 0:
            return None
        if len(self._atr_history) < ATR_LOOKBACK_DAYS:
            return None
        look = [
            int(row["atr_ticks"])
            for row in self._atr_history[-ATR_LOOKBACK_DAYS:]
        ]
        return int(round(float(np.mean(np.asarray(look)))))

    def _lookback_atr_ticks(self) -> Optional[int]:
        """ATR ticks used for TP1/stop sizing (atr_daily.json wins over manual)."""
        hist = self._history_atr_ticks()
        if hist is not None:
            return hist
        manual = self._active_manual_atr_pts()
        if manual is not None:
            return int(round(float(manual) * 4.0))
        return None

    def _session_atr_ticks(self) -> Optional[int]:
        """Developing Wilder ATR(14) on today's completed 15m RTH bars."""
        if self._atr_wilder is None or self._atr_wilder <= 0:
            return None
        return int(round(float(self._atr_wilder)))

    def _atr_source(self) -> str:
        if ATR_MULT <= 0 or ATR_LOOKBACK_DAYS <= 0:
            return "static"
        if self._history_atr_ticks() is not None:
            return "history"
        if self._active_manual_atr_pts() is not None:
            return "manual"
        return "none"

    def _effective_tp1_ticks(self) -> Optional[int]:
        """TP1 ticks from ATR lookback / manual override, or static fallback."""
        if ATR_MULT <= 0 or ATR_LOOKBACK_DAYS <= 0:
            return TP1_TICKS
        mean_atr = self._lookback_atr_ticks()
        if mean_atr is None:
            return None
        raw = int(round(mean_atr * ATR_MULT))
        if raw < TP1_MIN_TICKS:
            raw = TP1_MIN_TICKS
        if raw > TP1_MAX_TICKS:
            raw = TP1_MAX_TICKS
        return raw

    def apply_breakeven_stops(self) -> bool:
        """Move open-leg stops to entry if that improves them (BE@TP1)."""
        pos = self.position
        if not pos or not MOVE_BE:
            return False
        moved = False
        entry = pos.entry_price
        for leg in pos.legs:
            if not leg.open:
                continue
            if (
                (pos.direction == 1 and entry > leg.stop)
                or (pos.direction == -1 and entry < leg.stop)
            ):
                leg.stop = entry
                moved = True
        return moved

    def _unrealized_cents(self) -> int:
        ref_price = (
            self.mark_price if self.mark_price is not None else self.prev_price
        )
        if not self.position or ref_price is None:
            return 0
        unrealized = 0
        for leg in self.position.legs:
            if leg.open:
                leg_entry = (
                    leg.entry_price
                    if leg.entry_price is not None
                    else self.position.entry_price
                )
                ch = (ref_price - leg_entry) * self.position.direction
                unrealized += ch * TICK_CENTS * max(1, int(leg.qty))
        return unrealized

    def _mark_equity(self, unrealized_cents: int):
        """Track peak equity and max drawdown for the session day."""
        equity = self.daily_realized_cents + unrealized_cents
        if equity > self.equity_peak_cents:
            self.equity_peak_cents = equity
        drawdown = self.equity_peak_cents - equity
        if drawdown > self.max_drawdown_cents:
            self.max_drawdown_cents = drawdown

    def _update_crossing_state(
        self, price: int, ts: Optional[datetime] = None
    ):
        """Update POC crossing armed state."""
        if self.profile.poc == 0:
            return

        prev_state = self.state

        # Never overwrite an open position's state with arming flags
        if self.state != State.IN_POSITION:
            if self.origin == -1 and price > self.profile.poc:
                self.state = State.ARMED_SHORT
            elif self.origin == 1 and price < self.profile.poc:
                self.state = State.ARMED_LONG

        # Preserve prior origin when price prints directly on the POC
        if price > self.profile.poc:
            self.origin = 1
        elif price < self.profile.poc:
            self.origin = -1

        if self.diag and self.state != prev_state:
            self.diag.state_change(
                self.state.value,
                ts=ts,
                price=self._px(price),
                poc=self._px(self.profile.poc),
                vah=self._px(self.profile.vah),
                val=self._px(self.profile.val),
                origin=self.origin,
            )

    def _check_entry(
        self,
        price: int,
        ts: datetime,
        log_only_block: Optional[str] = None,
    ) -> Optional[dict]:
        """Check if entry conditions met."""
        if self.profile.vah == 0 or self.profile.val == 0:
            return None

        if self.state == State.ARMED_SHORT:
            trigger = self.profile.vah
            # Must be below VAH and cross up through it
            if (
                self.prev_price is not None
                and self.prev_price < trigger
                and price >= trigger
            ):
                dist = abs(self.profile.poc - trigger)
                if dist < MIN_POC_DIST:
                    if self.diag:
                        self.diag.near_miss(
                            "poc_distance",
                            ts=ts,
                            side="short",
                            price=self._px(price),
                            trigger=self._px(trigger),
                            poc=self._px(self.profile.poc),
                            dist_pts=dist / 4.0,
                            min_pts=MIN_POC_DIST / 4.0,
                        )
                    return None
                if log_only_block:
                    if self.diag:
                        self.diag.near_miss(
                            log_only_block,
                            ts=ts,
                            side="short",
                            price=self._px(price),
                            trigger=self._px(trigger),
                            poc=self._px(self.profile.poc),
                        )
                    return None
                if not self._cvd_entry_ok(-1, ts, side="short"):
                    return None
                return self._enter_position(-1, price, ts, trigger)

        elif self.state == State.ARMED_LONG:
            trigger = self.profile.val
            # Must be above VAL and cross down through it
            if (
                self.prev_price is not None
                and self.prev_price > trigger
                and price <= trigger
            ):
                dist = abs(self.profile.poc - trigger)
                if dist < MIN_POC_DIST:
                    if self.diag:
                        self.diag.near_miss(
                            "poc_distance",
                            ts=ts,
                            side="long",
                            price=self._px(price),
                            trigger=self._px(trigger),
                            poc=self._px(self.profile.poc),
                            dist_pts=dist / 4.0,
                            min_pts=MIN_POC_DIST / 4.0,
                        )
                    return None
                if log_only_block:
                    if self.diag:
                        self.diag.near_miss(
                            log_only_block,
                            ts=ts,
                            side="long",
                            price=self._px(price),
                            trigger=self._px(trigger),
                            poc=self._px(self.profile.poc),
                        )
                    return None
                if not self._cvd_entry_ok(1, ts, side="long"):
                    return None
                return self._enter_position(1, price, ts, trigger)

        return None

    def _cvd_entry_ok(self, direction: int, ts: datetime, *, side: str) -> bool:
        """Apply optional CVD slope / divergence filters at the trigger print."""
        ok, reason, snap = self.cvd.allows_entry(
            direction,
            require_slope=CVD_SLOPE_FILTER,
            require_div=CVD_DIV_FILTER,
            slope_secs=CVD_SLOPE_SECS,
            div_secs=CVD_DIV_SECS,
        )
        if ok:
            if self.diag and (CVD_SLOPE_FILTER or CVD_DIV_FILTER):
                self.diag.info(
                    "cvd_pass",
                    ts=ts,
                    side=side,
                    reason=reason,
                    slope=snap.slope,
                    slope_aligned=snap.slope_aligned,
                    swing_div=snap.swing_div,
                    samples=snap.samples,
                )
            return True
        if self.diag:
            self.diag.near_miss(
                reason,
                ts=ts,
                side=side,
                slope=snap.slope,
                slope_aligned=snap.slope_aligned,
                swing_div=snap.swing_div,
                samples=snap.samples,
                slope_secs=CVD_SLOPE_SECS,
                div_secs=CVD_DIV_SECS,
            )
        return False

    def _enter_position(
        self,
        direction: int,
        price: int,
        ts: datetime,
        trigger_price: int,
    ) -> dict:
        """Create entry action and initialize position."""
        self.position = Position(
            direction=direction,
            entry_price=price,
            entry_time=ts,
            total_lots_entered=LOTS,
            stop_ticks=STOP_TICKS,
            best_price=price,
            base_qty=LOTS,
        )
        self.state = State.IN_POSITION

        # Calculate targets and stops
        stop = price - direction * STOP_TICKS
        tp1_ticks = self._effective_tp1_ticks()
        if tp1_ticks is None:
            tp1_ticks = TP1_TICKS
        self._entry_tp1_ticks = tp1_ticks
        self._entry_stop_ticks = STOP_TICKS

        tp1_qty = max(1, int(TP1_LOTS))
        runner_qty = max(0, int(LOTS) - tp1_qty)

        # Leg 1: ATR-sized TP1 (champion) / static fallback
        self.position.legs[0].open = True
        self.position.legs[0].target = price + direction * tp1_ticks
        self.position.legs[0].stop = stop
        self.position.legs[0].kind = "tp1"
        self.position.legs[0].qty = tp1_qty
        self.position.legs[0].entry_price = price

        # Leg 2: Opposite VA edge ± pull/push (skipped on 1-lot size)
        opp_target = self.profile.val if direction == -1 else self.profile.vah
        if OPP_PULL_TICKS != 0:
            opp_target = opp_target - direction * OPP_PULL_TICKS
        if runner_qty > 0:
            self.position.legs[1].open = True
            self.position.legs[1].target = opp_target
            self.position.legs[1].stop = stop
            self.position.legs[1].kind = "opp"
            self.position.legs[1].qty = runner_qty
            self.position.legs[1].entry_price = price
        else:
            self.position.legs[1].open = False
            self.position.legs[1].qty = 0
            self.position.legs[1].kind = "opp"
            self.position.legs[1].entry_price = None

        self.total_commission_cents += LOTS * COMMISSION_CENTS

        if self.diag:
            self.diag.info(
                "entry",
                ts=ts,
                direction="short" if direction == -1 else "long",
                price=self._px(price),
                trigger=self._px(trigger_price),
                stop=self._px(stop),
                tp1=self._px(self.position.legs[0].target),
                tp1_ticks=tp1_ticks,
                tp1_pts=tp1_ticks / 4.0,
                atr_source=self._atr_source(),
                opp=self._px(opp_target),
                opp_pull_ticks=OPP_PULL_TICKS,
                poc=self._px(self.profile.poc),
                vah=self._px(self.profile.vah),
                val=self._px(self.profile.val),
                qty=LOTS,
                tp1_lots=tp1_qty,
                runner_lots=runner_qty,
                size_scale=SIZE_SCALE,
            )
            self.diag.state_change(
                self.state.value,
                ts=ts,
                price=self._px(price),
            )

        return {
            "action": "enter",
            "direction": "short" if direction == -1 else "long",
            "price": price,
            "quantity": LOTS,
            "size_scale": SIZE_SCALE,
            "legs": [
                {
                    "target": self.position.legs[0].target,
                    "stop": stop,
                    "kind": "tp1",
                    "qty": tp1_qty,
                },
                *(
                    [{
                        "target": self.position.legs[1].target,
                        "stop": stop,
                        "kind": "opp",
                        "qty": runner_qty,
                    }]
                    if runner_qty > 0
                    else []
                ),
            ],
            "timestamp": ts.isoformat(),
        }

    def sync_entry_fill_price(self, fill_ticks: int) -> Optional[list[dict]]:
        """Re-anchor entry, targets, and stop to the actual broker fill price."""
        pos = self.position
        if not pos or pos.direction == 0:
            return None
        stop_dist = pos.stop_ticks or self._entry_stop_ticks or STOP_TICKS
        pos.entry_price = fill_ticks
        pos.best_price = fill_ticks
        stop = fill_ticks - pos.direction * stop_dist
        pos.last_broker_stop = stop
        pos.legs[0].entry_price = fill_ticks
        pos.legs[0].stop = stop
        if pos.legs[0].target > 0:
            tp1_ticks = self._entry_tp1_ticks or self._effective_tp1_ticks() or TP1_TICKS
            pos.legs[0].target = fill_ticks + pos.direction * tp1_ticks

        legs_out = [
            {
                "target": pos.legs[0].target,
                "stop": stop,
                "kind": pos.legs[0].kind,
                "qty": max(1, int(pos.legs[0].qty)),
            }
        ]
        if len(pos.legs) > 1 and pos.legs[1].open and pos.legs[1].qty > 0:
            pos.legs[1].stop = stop
            if pos.legs[1].entry_price is None:
                pos.legs[1].entry_price = fill_ticks
            legs_out.append({
                "target": pos.legs[1].target,
                "stop": stop,
                "kind": pos.legs[1].kind,
                "qty": max(1, int(pos.legs[1].qty)),
            })
        return legs_out

    def abort_unfilled_entry(self, ts: Optional[datetime] = None):
        """Roll back local position state if the broker rejected an entry."""
        if not self.position:
            return
        lots_used = self.position.total_lots_entered or LOTS
        self.total_commission_cents = max(
            0, self.total_commission_cents - lots_used * COMMISSION_CENTS
        )
        self.position = None
        self.state = State.FLAT
        if self.diag:
            self.diag.info("entry_aborted", ts=ts)
            self.diag.state_change(self.state.value, ts=ts)

    def abort_pyramid_add(self, ts: Optional[datetime] = None) -> None:
        """Roll back local pyramid unit if broker rejected the add order."""
        pos = self.position
        if not pos or len(pos.legs) < 2 or pos.legs[1].kind != "pyramid":
            return
        add_qty = max(0, int(pos.legs[1].qty))
        pos.legs[1].open = False
        pos.legs[1].qty = 0
        pos.legs[1].entry_price = None
        pos.total_lots_entered = max(pos.base_qty, pos.total_lots_entered - add_qty)
        self.total_commission_cents = max(
            0, self.total_commission_cents - add_qty * COMMISSION_CENTS
        )
        if self.diag:
            self.diag.info("pyramid_aborted", ts=ts, qty=add_qty)

    def _on_tick_combine_vwap(
        self,
        price: int,
        ts: datetime,
        prev_vwap_ticks: float,
        prev_vwap_std: float,
    ) -> list[dict]:
        """Combine VWAP mode (V5): RTH VWAP ± 1.5σ breakout, 1.0× ATR stop, 1.5× ATR TP, $1,450 day cap."""
        actions: list[dict] = []
        cfg = get_strategy_mode("combine_vwap")
        sigma_mult = float(cfg["sigma_mult"])
        cap_dollars = float(cfg["daily_profit_cap_dollars"])
        cap_cents = int(round(cap_dollars * 100.0))

        if self.daily_realized_cents >= cap_cents:
            self._daily_profit_cap_hit = True

        # Check daily profit cap on open position (protect 50% consistency rule)
        if self.position and self.position.direction != 0:
            cur_daily_cents = self.daily_realized_cents + self._unrealized_cents()
            if cur_daily_cents >= cap_cents:
                self._daily_profit_cap_hit = True
                actions.extend(self._close_all("daily_profit_cap", price, ts))
                self.prev_price = price
                self._mark_equity(self._unrealized_cents())
                return actions

            exit_actions = self._check_exits(price, ts)
            if exit_actions:
                actions.extend(exit_actions)
                if self.daily_realized_cents >= cap_cents:
                    self._daily_profit_cap_hit = True
                if self.state == State.FLAT:
                    self._update_vwap_inside_flag(price, sigma_mult)
                    self.prev_price = price
                    self._mark_equity(self._unrealized_cents())
                    return actions

        # Check breakout entry across prior-tick VWAP ± 1.5σ
        if (
            not self.position
            and self.prev_price is not None
            and prev_vwap_ticks > 0.0
            and prev_vwap_std > 0.0
            and self._was_inside_vwap
        ):
            upper = int(round(prev_vwap_ticks + sigma_mult * prev_vwap_std))
            lower = int(round(prev_vwap_ticks - sigma_mult * prev_vwap_std))
            band_dist = int(round(sigma_mult * prev_vwap_std))
            sig_dir = 0
            sig_trig = 0
            if self.prev_price < upper and price > upper:
                sig_dir = 1
                sig_trig = upper
            elif self.prev_price > lower and price < lower:
                sig_dir = -1
                sig_trig = lower

            if sig_dir != 0:
                atr5 = self._lookback_atr_ticks()
                min_atr5 = min_atr5_ticks_for_mode("combine_vwap", INSTRUMENT)
                cooldown_ok = self._cooldown_until is None or ts >= self._cooldown_until
                max_trades = int(cfg["max_daily_trades"])
                block = None
                if not self.entries_enabled:
                    block = "entries_disabled"
                elif self.entries_paused:
                    block = "entries_paused"
                elif not self.entry_window_open:
                    block = "outside_entry_window"
                elif self._daily_profit_cap_hit:
                    block = "daily_profit_cap"
                elif len(self.daily_trades) >= max_trades:
                    block = "max_daily_trades"
                elif not cooldown_ok:
                    block = "cooldown"
                elif atr5 is None or atr5 <= 0:
                    block = "atr_not_warm"
                elif atr5 < min_atr5:
                    block = "atr_below_min"
                elif band_dist < max(8, int(round(atr5 * float(cfg["min_band_atr_mult"])))):
                    block = "vwap_band_too_narrow"

                if block:
                    if self.diag:
                        self.diag.near_miss(
                            block,
                            ts=ts,
                            side="long" if sig_dir == 1 else "short",
                            price=self._px(price),
                            trigger=self._px(sig_trig),
                            vwap=round(prev_vwap_ticks / 4.0, 2),
                        )
                else:
                    actions.append(
                        self._enter_combine_vwap(sig_dir, price, ts, sig_trig, atr5)
                    )

        self._update_vwap_inside_flag(price, sigma_mult)
        self.prev_price = price
        self._mark_equity(self._unrealized_cents())
        return actions

    def _update_vwap_inside_flag(self, price: int, sigma_mult: float) -> None:
        hi, lo = self.vwap.band_ticks(sigma_mult)
        if hi > 0 and lo > 0:
            if lo < price < hi:
                self._was_inside_vwap = True
            elif price >= hi or price <= lo:
                self._was_inside_vwap = False

    def _enter_combine_vwap(
        self,
        direction: int,
        price: int,
        ts: datetime,
        trigger_price: int,
        atr5_ticks: int,
    ) -> dict:
        cfg = get_strategy_mode("combine_vwap")
        dyn = dynamic_lots_for_atr_risk(
            INSTRUMENT,
            TARGET_RISK_DOLLARS,
            atr5_ticks,
            stop_atr_mult=float(cfg["stop_atr_mult"]),
        )
        qty = int(dyn["lots"])
        stop_ticks = int(dyn["stop_ticks"])
        tp_ticks = max(12, int(round(atr5_ticks * float(cfg["target_atr_mult"]))))
        stop = price - direction * stop_ticks
        target = price + direction * tp_ticks

        self.position = Position(
            direction=direction,
            entry_price=price,
            entry_time=ts,
            total_lots_entered=qty,
            stop_ticks=stop_ticks,
            best_price=price,
            base_qty=qty,
            last_broker_stop=stop,
        )
        self.state = State.IN_POSITION
        self._entry_tp1_ticks = tp_ticks
        self._entry_stop_ticks = stop_ticks
        self._cooldown_until = ts + timedelta(minutes=15)
        self._was_inside_vwap = False

        self.position.legs[0].open = True
        self.position.legs[0].target = target
        self.position.legs[0].stop = stop
        self.position.legs[0].kind = "tp1"
        self.position.legs[0].qty = qty
        self.position.legs[0].entry_price = price

        self.position.legs[1].open = False
        self.position.legs[1].qty = 0
        self.position.legs[1].kind = "opp"

        self.total_commission_cents += qty * COMMISSION_CENTS

        if self.diag:
            self.diag.info(
                "entry",
                ts=ts,
                strategy_mode="combine_vwap",
                direction="long" if direction == 1 else "short",
                price=self._px(price),
                trigger=self._px(trigger_price),
                stop=self._px(stop),
                tp1=self._px(target),
                qty=qty,
                atr5_pts=atr5_ticks / 4.0,
                target_risk=TARGET_RISK_DOLLARS,
            )
            self.diag.state_change(self.state.value, ts=ts, price=self._px(price))

        return {
            "action": "enter",
            "strategy_mode": "combine_vwap",
            "direction": "long" if direction == 1 else "short",
            "price": price,
            "quantity": qty,
            "size_scale": SIZE_SCALE,
            "legs": [
                {
                    "target": target,
                    "stop": stop,
                    "kind": "tp1",
                    "qty": qty,
                }
            ],
            "timestamp": ts.isoformat(),
        }

    def _on_tick_xfa_breakout(
        self,
        price: int,
        ts: datetime,
        prev_vwap_ticks: float,
        prev_vwap_slope: int,
        prev_tpo_poc: int,
        prev_tpo_vah: int,
        prev_tpo_val: int,
    ) -> list[dict]:
        """XFA Breakout mode (P2b): 30m TPO VA breakout + VWAP slope + VWAP trail + 0.5x pyramid @ +1.5R."""
        actions: list[dict] = []
        entered = False

        # 1. Manage open trade: stops first, then BE/VWAP trail & +1.5R house-money pyramid
        if self.position and self.position.direction != 0:
            exit_actions = self._check_exits(price, ts)
            if exit_actions:
                actions.extend(exit_actions)
                if self.state == State.FLAT:
                    self.prev_price = price
                    self._mark_equity(self._unrealized_cents())
                    return actions
            if self.position and self.position.direction != 0:
                actions.extend(
                    self._manage_xfa_position(price, ts, prev_vwap_ticks)
                )

        # 2. Check TPO breakout entry when armed and flat
        if (
            not self.position
            and self.state in (State.ARMED_LONG, State.ARMED_SHORT)
            and self.prev_price is not None
            and prev_tpo_poc > 0
            and prev_tpo_vah > 0
            and prev_tpo_val > 0
        ):
            sig_dir = 0
            sig_trig = 0
            # Trade-through breakout: allow 1-tick step (vah-1 -> vah -> vah+1)
            if self.state == State.ARMED_LONG and price > prev_tpo_vah:
                sig_dir = 1
                sig_trig = prev_tpo_vah
            elif self.state == State.ARMED_SHORT and price < prev_tpo_val:
                sig_dir = -1
                sig_trig = prev_tpo_val

            if sig_dir != 0:
                cfg = get_strategy_mode("xfa_breakout")
                atr5 = self._lookback_atr_ticks()
                min_atr5 = min_atr5_ticks_for_mode("xfa_breakout", INSTRUMENT)
                cooldown_ok = self._cooldown_until is None or ts >= self._cooldown_until
                max_trades = int(cfg["max_daily_trades"])
                vwap_ok = prev_vwap_ticks > 0.0 and (
                    (sig_dir == 1 and float(price) > prev_vwap_ticks and prev_vwap_slope > 0)
                    or (sig_dir == -1 and float(price) < prev_vwap_ticks and prev_vwap_slope < 0)
                )

                block = None
                if not self.entries_enabled:
                    block = "entries_disabled"
                elif self.entries_paused:
                    block = "entries_paused"
                elif not self.entry_window_open:
                    block = "outside_entry_window"
                elif len(self.daily_trades) >= max_trades:
                    block = "max_daily_trades"
                elif not cooldown_ok:
                    block = "cooldown"
                elif atr5 is None or atr5 <= 0:
                    block = "atr_not_warm"
                elif atr5 < min_atr5:
                    block = "atr_below_min"
                elif abs(prev_tpo_poc - sig_trig) < max(8, int(round(atr5 * float(cfg["min_poc_atr_mult"])))):
                    block = "tpo_poc_distance"
                elif not vwap_ok:
                    block = "vwap_slope_misaligned"

                if block:
                    if self.diag:
                        self.diag.near_miss(
                            block,
                            ts=ts,
                            side="long" if sig_dir == 1 else "short",
                            price=self._px(price),
                            trigger=self._px(sig_trig),
                            tpo_poc=self._px(prev_tpo_poc),
                            vwap=round(prev_vwap_ticks / 4.0, 2) if prev_vwap_ticks > 0 else None,
                            vwap_slope=prev_vwap_slope,
                        )
                else:
                    actions.append(
                        self._enter_xfa_breakout(sig_dir, price, ts, sig_trig, atr5)
                    )
                    entered = True

        # 3. Update TPO POC crossing state & stale outside-VA disarm
        if not entered and prev_tpo_poc > 0:
            prev_state = self.state
            if self.state != State.IN_POSITION:
                if self.origin == -1 and price > prev_tpo_poc:
                    self.state = State.ARMED_LONG   # Breakout UP through TPO VAH
                elif self.origin == 1 and price < prev_tpo_poc:
                    self.state = State.ARMED_SHORT  # Breakout DOWN through TPO VAL
            if price > prev_tpo_poc:
                self.origin = 1
            elif price < prev_tpo_poc:
                self.origin = -1
            if self.tpo.poc > 0 and self.tpo.poc != prev_tpo_poc:
                if price > self.tpo.poc:
                    self.origin = 1
                elif price < self.tpo.poc:
                    self.origin = -1
            if self.diag and self.state != prev_state:
                self.diag.state_change(
                    self.state.value,
                    ts=ts,
                    price=self._px(price),
                    tpo_poc=self._px(self.tpo.poc),
                    tpo_vah=self._px(self.tpo.vah),
                    tpo_val=self._px(self.tpo.val),
                    origin=self.origin,
                )
        elif self.prev_price is None and self.tpo.poc > 0:
            self.origin = 1 if price > self.tpo.poc else (-1 if price < self.tpo.poc else 0)

        # Stale outside TPO VA disarm (strictly outside, not on exact touch tick)
        if not self.position and self.tpo.vah > 0 and self.tpo.val > 0:
            if self.state == State.ARMED_LONG and price > self.tpo.vah:
                self.state = State.FLAT
                if self.diag:
                    self.diag.state_change(
                        State.FLAT.value, ts=ts, price=self._px(price), reason="stale_outside_tpo_vah"
                    )
            elif self.state == State.ARMED_SHORT and price < self.tpo.val:
                self.state = State.FLAT
                if self.diag:
                    self.diag.state_change(
                        State.FLAT.value, ts=ts, price=self._px(price), reason="stale_outside_tpo_val"
                    )

        self.prev_price = price
        self._mark_equity(self._unrealized_cents())
        return actions

    def _enter_xfa_breakout(
        self,
        direction: int,
        price: int,
        ts: datetime,
        trigger_price: int,
        atr5_ticks: int,
    ) -> dict:
        cfg = get_strategy_mode("xfa_breakout")
        dyn = dynamic_lots_for_atr_risk(
            INSTRUMENT,
            TARGET_RISK_DOLLARS,
            atr5_ticks,
            stop_atr_mult=float(cfg["stop_atr_mult"]),
        )
        qty = int(dyn["lots"])
        stop_ticks = int(dyn["stop_ticks"])
        stop = price - direction * stop_ticks

        self.position = Position(
            direction=direction,
            entry_price=price,
            entry_time=ts,
            total_lots_entered=qty,
            stop_ticks=stop_ticks,
            best_price=price,
            base_qty=qty,
            last_broker_stop=stop,
        )
        self.state = State.IN_POSITION
        self._entry_tp1_ticks = None
        self._entry_stop_ticks = stop_ticks
        self._cooldown_until = ts + timedelta(minutes=15)

        # Stop-only trend leg (target=0 -> rides BE + VWAP trail to 16:00 ET)
        self.position.legs[0].open = True
        self.position.legs[0].target = 0
        self.position.legs[0].stop = stop
        self.position.legs[0].kind = "trail"
        self.position.legs[0].qty = qty
        self.position.legs[0].entry_price = price

        self.position.legs[1].open = False
        self.position.legs[1].qty = 0
        self.position.legs[1].kind = "pyramid"

        self.total_commission_cents += qty * COMMISSION_CENTS

        if self.diag:
            self.diag.info(
                "entry",
                ts=ts,
                strategy_mode="xfa_breakout",
                direction="long" if direction == 1 else "short",
                price=self._px(price),
                trigger=self._px(trigger_price),
                stop=self._px(stop),
                qty=qty,
                atr5_pts=atr5_ticks / 4.0,
                tpo_poc=self._px(self.tpo.poc),
                tpo_vah=self._px(self.tpo.vah),
                tpo_val=self._px(self.tpo.val),
                vwap=round(self.vwap.vwap_ticks / 4.0, 2) if self.vwap.vwap_ticks > 0 else None,
            )
            self.diag.state_change(self.state.value, ts=ts, price=self._px(price))

        return {
            "action": "enter",
            "strategy_mode": "xfa_breakout",
            "direction": "long" if direction == 1 else "short",
            "price": price,
            "quantity": qty,
            "size_scale": SIZE_SCALE,
            "legs": [
                {
                    "target": 0,
                    "stop": stop,
                    "kind": "trail",
                    "qty": qty,
                }
            ],
            "timestamp": ts.isoformat(),
        }

    def _manage_xfa_position(
        self, price: int, ts: datetime, prev_vwap_ticks: float
    ) -> list[dict]:
        """Manage BE@+1R, developing VWAP trail, and +1.5R 0.5x house-money pyramid."""
        actions: list[dict] = []
        pos = self.position
        if not pos or pos.direction == 0 or pos.stop_ticks <= 0:
            return actions

        cfg = get_strategy_mode("xfa_breakout")
        d = pos.direction
        if (d == 1 and price > pos.best_price) or (d == -1 and price < pos.best_price):
            pos.best_price = price

        fav = (pos.best_price - pos.entry_price) * d
        cur_fav = (price - pos.entry_price) * d
        cur_stop = pos.legs[0].stop
        desired_stop = cur_stop
        stop_reason = None

        # 1. BE + VWAP trail at +1.0R
        if not pos.be_armed and fav >= pos.stop_ticks:
            pos.be_armed = True
            pos.vwap_trail_armed = True
            if (d == 1 and pos.entry_price > desired_stop) or (d == -1 and pos.entry_price < desired_stop):
                desired_stop = pos.entry_price
                stop_reason = "move_be"

        if pos.vwap_trail_armed and prev_vwap_ticks > 0.0:
            vw_stop = int(round(prev_vwap_ticks))
            # Never push stop across current market price
            if (d == 1 and vw_stop < price and vw_stop > desired_stop) or (
                d == -1 and vw_stop > price and vw_stop < desired_stop
            ):
                desired_stop = vw_stop
                stop_reason = stop_reason or "vwap_trail"

        # 2. House-money pyramid add at +1.5R before 14:00 ET (0.5x base, unified stop -> +0.5R)
        ah, am = cfg["add_cutoff"]
        add_cutoff = clock(ah, am)
        pyr_trig = int(round(pos.stop_ticks * float(cfg["pyramid_trigger_atr_mult"])))
        pyr_floor_off = int(round(pos.stop_ticks * float(cfg["pyramid_stop_floor_atr_mult"])))
        pyr_fired = False

        if (
            not pos.pyramid_done
            and ts.astimezone(EASTERN).time() < add_cutoff
            and cur_fav >= pyr_trig
            and self.entries_enabled
            and not self.entries_paused
        ):
            add_qty = pyramid_add_lots(pos.base_qty, float(cfg["pyramid_size_frac"]))
            if add_qty <= 0:
                pos.pyramid_done = True
            else:
                floor_stop = pos.entry_price + d * pyr_floor_off
                if (d == 1 and floor_stop > desired_stop) or (d == -1 and floor_stop < desired_stop):
                    desired_stop = floor_stop

                # Ensure unified stop stays strictly protective below/above add fill price
                if (d == 1 and desired_stop < price) or (d == -1 and desired_stop > price):
                    pos.legs[0].stop = desired_stop
                    pos.legs[1].open = True
                    pos.legs[1].kind = "pyramid"
                    pos.legs[1].qty = add_qty
                    pos.legs[1].entry_price = price
                    pos.legs[1].target = 0
                    pos.legs[1].stop = desired_stop
                    pos.pyramid_done = True
                    pos.be_armed = True
                    pos.vwap_trail_armed = True
                    pos.total_lots_entered += add_qty
                    pos.last_broker_stop = desired_stop
                    self.total_commission_cents += add_qty * COMMISSION_CENTS
                    pyr_fired = True

                    total_qty = self.open_leg_count()
                    if self.diag:
                        self.diag.info(
                            "pyramid_add",
                            ts=ts,
                            direction="long" if d == 1 else "short",
                            add_price=self._px(price),
                            add_qty=add_qty,
                            total_qty=total_qty,
                            new_stop=self._px(desired_stop),
                        )
                    actions.append({
                        "action": "pyramid_add",
                        "direction": "long" if d == 1 else "short",
                        "price": price,
                        "quantity": add_qty,
                        "total_qty": total_qty,
                        "new_stop": desired_stop,
                        "timestamp": ts.isoformat(),
                    })

        # 3. Apply stop ratchet (if not already emitted with pyramid_add)
        if not pyr_fired and desired_stop != cur_stop:
            for leg in pos.legs:
                if leg.open:
                    leg.stop = desired_stop
            last_sent = pos.last_broker_stop if pos.last_broker_stop is not None else cur_stop
            improvement = (desired_stop - last_sent) * d
            # Always send BE immediately; throttle routine VWAP ratchets to >= 4 ticks (1 pt)
            if stop_reason == "move_be" or improvement >= 4:
                pos.last_broker_stop = desired_stop
                if self.diag:
                    self.diag.info(
                        "update_stop",
                        ts=ts,
                        reason=stop_reason or "vwap_trail",
                        stop=self._px(desired_stop),
                        qty=self.open_leg_count(),
                    )
                actions.append({
                    "action": "update_stop",
                    "price": desired_stop,
                    "quantity": self.open_leg_count(),
                    "reason": stop_reason or "vwap_trail",
                    "timestamp": ts.isoformat(),
                })

        return actions

    def _check_exits(self, price: int, ts: datetime) -> list[dict]:
        """Check if any legs should exit."""
        actions = []
        pos = self.position
        if not pos or pos.direction == 0:
            return actions

        all_closed = True

        for i, leg in enumerate(pos.legs):
            if not leg.open:
                continue

            # Check stop first (gap-through aware, matching sweep.py / backtest_va.py)
            stop_hit = False
            if pos.direction == 1 and price <= leg.stop:
                stop_hit = True
                fill = min(leg.stop, price) - STOP_SLIP_TICKS
            elif pos.direction == -1 and price >= leg.stop:
                stop_hit = True
                fill = max(leg.stop, price) + STOP_SLIP_TICKS

            if stop_hit:
                qty = max(1, int(leg.qty))
                leg.open = False
                leg.filled_price = fill
                leg.filled_time = ts
                leg_entry = leg.entry_price if leg.entry_price is not None else pos.entry_price
                ch = (fill - leg_entry) * pos.direction
                pos.gross_pnl_cents += ch * TICK_CENTS * qty
                actions.append({
                    "action": "exit",
                    "leg": i,
                    "kind": leg.kind,
                    "price": fill,
                    "quantity": qty,
                    "reason": "stop",
                    "timestamp": ts.isoformat(),
                })
                if self.diag:
                    self.diag.info(
                        "exit",
                        ts=ts,
                        reason="stop",
                        leg=i,
                        kind=leg.kind,
                        qty=qty,
                        fill=self._px(fill),
                        entry=self._px(leg_entry),
                    )
                continue

            # Check target (skip when target <= 0, e.g. XFA trailing-stop legs)
            target_hit = False
            if leg.target > 0:
                if pos.direction == 1 and price >= leg.target:
                    target_hit = True
                    fill = leg.target
                elif pos.direction == -1 and price <= leg.target:
                    target_hit = True
                    fill = leg.target

            if target_hit:
                qty = max(1, int(leg.qty))
                leg.open = False
                leg.filled_price = fill
                leg.filled_time = ts
                leg_entry = leg.entry_price if leg.entry_price is not None else pos.entry_price
                ch = (fill - leg_entry) * pos.direction
                pos.gross_pnl_cents += ch * TICK_CENTS * qty
                actions.append({
                    "action": "exit",
                    "leg": i,
                    "kind": leg.kind,
                    "price": fill,
                    "quantity": qty,
                    "reason": "target",
                    "timestamp": ts.isoformat(),
                })
                if self.diag:
                    self.diag.info(
                        "exit",
                        ts=ts,
                        reason="target",
                        leg=i,
                        kind=leg.kind,
                        qty=qty,
                        fill=self._px(fill),
                        entry=self._px(leg_entry),
                    )
                # Champion: after TP1, move surviving stops to breakeven
                if (
                    self.strategy_mode == "value_area"
                    and leg.kind == "tp1"
                    and self.apply_breakeven_stops()
                ):
                    actions.append({
                        "action": "move_be",
                        "price": pos.entry_price,
                        "timestamp": ts.isoformat(),
                    })
                    if self.diag:
                        self.diag.info(
                            "move_be",
                            ts=ts,
                            entry=self._px(pos.entry_price),
                        )
                continue

            all_closed = False

        if all_closed:
            actions.extend(self._record_trade(ts))
            self.position = None
            self.state = State.FLAT
            if self.diag:
                self.diag.state_change(self.state.value, ts=ts)

        return actions

    def _close_all(self, reason: str, price: int, ts: datetime) -> list[dict]:
        """Force close all legs at market."""
        actions = []
        pos = self.position
        if not pos:
            return actions

        fill = (
            price - STOP_SLIP_TICKS
            if pos.direction == 1
            else price + STOP_SLIP_TICKS
        )

        for i, leg in enumerate(pos.legs):
            if leg.open:
                qty = max(1, int(leg.qty))
                leg.open = False
                leg.filled_price = fill
                leg.filled_time = ts
                leg_entry = leg.entry_price if leg.entry_price is not None else pos.entry_price
                ch = (fill - leg_entry) * pos.direction
                pos.gross_pnl_cents += ch * TICK_CENTS * qty
                actions.append({
                    "action": "exit",
                    "leg": i,
                    "kind": leg.kind,
                    "price": fill,
                    "quantity": qty,
                    "reason": reason,
                    "timestamp": ts.isoformat(),
                })
                if self.diag:
                    self.diag.info(
                        "exit",
                        ts=ts,
                        reason=reason,
                        leg=i,
                        kind=leg.kind,
                        qty=qty,
                        fill=self._px(fill),
                        entry=self._px(pos.entry_price),
                    )

        actions.extend(self._record_trade(ts))
        self.position = None
        self.state = State.FLAT
        if self.diag:
            self.diag.state_change(self.state.value, ts=ts)
        return actions

    def _close_n_legs(
        self, n: int, reason: str, price: int, ts: datetime
    ) -> list[dict]:
        """Close up to n contracts at mark (broker size reconciliation)."""
        actions = []
        pos = self.position
        if not pos or n <= 0:
            return actions

        fill = (
            price - STOP_SLIP_TICKS
            if pos.direction == 1
            else price + STOP_SLIP_TICKS
        )
        remaining = int(n)
        for i, leg in enumerate(pos.legs):
            if remaining <= 0:
                break
            if not leg.open:
                continue
            leg_qty = max(1, int(leg.qty))
            take = min(leg_qty, remaining)
            leg_entry = leg.entry_price if leg.entry_price is not None else pos.entry_price
            ch = (fill - leg_entry) * pos.direction
            pos.gross_pnl_cents += ch * TICK_CENTS * take
            if take >= leg_qty:
                leg.open = False
                leg.filled_price = fill
                leg.filled_time = ts
                leg.qty = 0
            else:
                leg.qty = leg_qty - take
            actions.append({
                "action": "exit",
                "leg": i,
                "kind": leg.kind,
                "price": fill,
                "quantity": take,
                "reason": reason,
                "timestamp": ts.isoformat(),
            })
            if self.diag:
                self.diag.info(
                    "exit",
                    ts=ts,
                    reason=reason,
                    leg=i,
                    kind=leg.kind,
                    qty=take,
                    fill=self._px(fill),
                    entry=self._px(pos.entry_price),
                )
            remaining -= take

        if not any(leg.open for leg in pos.legs):
            actions.extend(self._record_trade(ts))
            self.position = None
            self.state = State.FLAT
            if self.diag:
                self.diag.state_change(self.state.value, ts=ts)

        return actions

    def open_leg_count(self) -> int:
        """Open contract count (sum of leg qty), used for broker sync."""
        if not self.position:
            return 0
        return sum(
            max(1, int(leg.qty)) for leg in self.position.legs if leg.open
        )

    def remaining_stop_qty(self) -> int:
        return self.open_leg_count()

    def _record_trade(self, ts: datetime) -> list[dict]:
        """Record completed trade to history."""
        pos = self.position
        if not pos:
            return []

        lots_entered = pos.total_lots_entered or LOTS
        commission = lots_entered * COMMISSION_CENTS
        net = pos.gross_pnl_cents - commission

        summary = TradeSummary(
            date=self.session_date or ts.astimezone(EASTERN).date().isoformat(),
            entry_time=pos.entry_time.isoformat() if pos.entry_time else "",
            exit_time=ts.isoformat(),
            direction="long" if pos.direction == 1 else "short",
            entry_price=pos.entry_price / 4.0,
            gross_pnl=pos.gross_pnl_cents / 100.0,
            commission=commission / 100.0,
            net_pnl=net / 100.0,
            exit_reasons=[
                {
                    "leg": i,
                    "kind": leg.kind,
                    "price": leg.filled_price / 4.0 if leg.filled_price else 0,
                    "time": (
                        leg.filled_time.isoformat() if leg.filled_time else ""
                    ),
                }
                for i, leg in enumerate(pos.legs)
            ],
        )

        self.daily_trades.append(summary)
        self.daily_realized_cents += net

        return [{
            "action": "trade_summary",
            "data": asdict(summary),
        }]

    def get_status(self) -> dict:
        """Get current engine status."""
        unrealized = self._unrealized_cents()
        self._mark_equity(unrealized)
        daily_pnl = self.daily_realized_cents + unrealized

        mode_cfg = get_strategy_mode(self.strategy_mode)
        atr_ticks = self._lookback_atr_ticks()
        hist_atr_ticks = self._history_atr_ticks()
        session_atr_ticks = self._session_atr_ticks()
        min_atr5 = min_atr5_ticks_for_mode(self.strategy_mode, INSTRUMENT)
        vwap_snap = self.vwap.snapshot(float(mode_cfg.get("sigma_mult", 1.5)))
        tpo_snap = self.tpo.snapshot()

        trigger = None
        trigger_side = None
        poc_dist_ok = None
        armed = False
        atr_warm = False
        cvd_ok = True
        cvd_reason = "cvd_filters_off"
        cvd_snap = self.cvd.snapshot(
            0, slope_secs=CVD_SLOPE_SECS, div_secs=CVD_DIV_SECS
        )

        if self.strategy_mode == "combine_vwap":
            sigma_mult = float(mode_cfg["sigma_mult"])
            hi_b, lo_b = self.vwap.band_ticks(sigma_mult)
            band_dist = self.vwap.band_dist_ticks(sigma_mult)
            atr_warm = atr_ticks is not None and atr_ticks >= min_atr5
            armed = bool(self._was_inside_vwap and hi_b > 0 and lo_b > 0 and not self.position)
            if armed:
                trigger_side = "both"
                trigger = hi_b / 4.0
            if atr_ticks and band_dist > 0:
                poc_dist_ok = band_dist >= max(
                    8, int(round(atr_ticks * float(mode_cfg["min_band_atr_mult"])))
                )
            tp1_ticks = (
                max(12, int(round(atr_ticks * float(mode_cfg["target_atr_mult"]))))
                if atr_ticks
                else None
            )
            max_trades = int(mode_cfg["max_daily_trades"])
            can_enter = bool(
                self.entries_enabled
                and not self.entries_paused
                and self.entry_window_open
                and not self._daily_profit_cap_hit
                and len(self.daily_trades) < max_trades
                and armed
                and not self.position
                and poc_dist_ok is True
                and atr_warm
            )
        elif self.strategy_mode == "xfa_breakout":
            atr_warm = atr_ticks is not None and atr_ticks >= min_atr5
            armed = self.state in (State.ARMED_SHORT, State.ARMED_LONG)
            if self.state == State.ARMED_LONG and self.tpo.vah > 0:
                trigger = self.tpo.vah / 4.0
                trigger_side = "long"
                if atr_ticks:
                    poc_dist_ok = abs(self.tpo.poc - self.tpo.vah) >= max(
                        8, int(round(atr_ticks * float(mode_cfg["min_poc_atr_mult"])))
                    )
            elif self.state == State.ARMED_SHORT and self.tpo.val > 0:
                trigger = self.tpo.val / 4.0
                trigger_side = "short"
                if atr_ticks:
                    poc_dist_ok = abs(self.tpo.poc - self.tpo.val) >= max(
                        8, int(round(atr_ticks * float(mode_cfg["min_poc_atr_mult"])))
                    )
            tp1_ticks = None
            max_trades = int(mode_cfg["max_daily_trades"])
            vwap_aligned = (
                (trigger_side == "long" and self.vwap.slope > 0)
                or (trigger_side == "short" and self.vwap.slope < 0)
            )
            can_enter = bool(
                self.entries_enabled
                and not self.entries_paused
                and self.entry_window_open
                and len(self.daily_trades) < max_trades
                and armed
                and not self.position
                and poc_dist_ok is True
                and atr_warm
                and vwap_aligned
            )
        else:
            if self.state == State.ARMED_SHORT and self.profile.vah:
                trigger = self.profile.vah / 4.0
                trigger_side = "short"
                poc_dist_ok = abs(self.profile.poc - self.profile.vah) >= (
                    MIN_POC_DIST
                )
            elif self.state == State.ARMED_LONG and self.profile.val:
                trigger = self.profile.val / 4.0
                trigger_side = "long"
                poc_dist_ok = abs(self.profile.poc - self.profile.val) >= (
                    MIN_POC_DIST
                )

            armed = self.state in (State.ARMED_SHORT, State.ARMED_LONG)
            tp1_ticks = self._effective_tp1_ticks()
            atr_warm = tp1_ticks is not None
            armed_dir = (
                -1 if self.state == State.ARMED_SHORT
                else 1 if self.state == State.ARMED_LONG
                else 0
            )
            cvd_snap = self.cvd.snapshot(
                armed_dir, slope_secs=CVD_SLOPE_SECS, div_secs=CVD_DIV_SECS
            )
            if CVD_SLOPE_FILTER or CVD_DIV_FILTER:
                if armed_dir != 0:
                    cvd_ok, cvd_reason, cvd_snap = self.cvd.allows_entry(
                        armed_dir,
                        require_slope=CVD_SLOPE_FILTER,
                        require_div=CVD_DIV_FILTER,
                        slope_secs=CVD_SLOPE_SECS,
                        div_secs=CVD_DIV_SECS,
                    )
                else:
                    cvd_ok = cvd_snap.ready
                    cvd_reason = "cvd_ok" if cvd_ok else "cvd_not_ready"
            can_enter = bool(
                self.entries_enabled
                and not self.entries_paused
                and self.entry_window_open
                and armed
                and not self.position
                and poc_dist_ok
                and atr_warm
                and cvd_ok
            )

        last_ticks = (
            self.mark_price if self.mark_price is not None else self.prev_price
        )

        return {
            "strategy_mode": self.strategy_mode,
            "strategy_mode_label": mode_cfg["label"],
            "state": self.state.value,
            "in_position": (
                self.position is not None and self.position.direction != 0
            ),
            "direction": (
                "long"
                if self.position and self.position.direction == 1
                else "short"
                if self.position and self.position.direction == -1
                else "flat"
            ),
            "entry_price": (
                self.position.entry_price / 4.0 if self.position else 0
            ),
            "last_price": last_ticks / 4.0 if last_ticks is not None else None,
            "unrealized_pnl": unrealized / 100.0,
            "daily_pnl": daily_pnl / 100.0,
            "realized_pnl": self.daily_realized_cents / 100.0,
            "max_drawdown": self.max_drawdown_cents / 100.0,
            "entries_enabled": self.entries_enabled,
            "entries_paused": self.entries_paused,
            "entry_window_open": self.entry_window_open,
            "friday_blocked": self.friday_blocked,
            "rth_active": self.rth_active,
            "origin": self.origin,
            "armed": armed,
            "trigger_side": trigger_side,
            "trigger_price": trigger,
            "poc_distance_ok": poc_dist_ok,
            "can_enter": can_enter,
            "daily_trades": len(self.daily_trades),
            "max_daily_trades": int(mode_cfg["max_daily_trades"]),
            "daily_profit_cap_dollars": mode_cfg["daily_profit_cap_dollars"],
            "daily_profit_cap_hit": self._daily_profit_cap_hit,
            "total_commission": self.total_commission_cents / 100.0,
            "instrument": INSTRUMENT,
            "champion": instrument_status(atr_ticks=atr_ticks),
            "vwap": vwap_snap,
            "tpo": tpo_snap,
            "cvd": {
                "slope_filter": CVD_SLOPE_FILTER,
                "div_filter": CVD_DIV_FILTER,
                "slope_secs": CVD_SLOPE_SECS,
                "div_secs": CVD_DIV_SECS,
                "ready": cvd_snap.ready,
                "samples": cvd_snap.samples,
                "cvd": cvd_snap.cvd,
                "slope": cvd_snap.slope,
                "slope_aligned": cvd_snap.slope_aligned,
                "swing_div": cvd_snap.swing_div,
                "ok": cvd_ok,
                "reason": cvd_reason,
            },
            "atr": {
                "manual_pts": self._active_manual_atr_pts(),
                "manual_date": (
                    self._manual_atr_date
                    if self._active_manual_atr_pts() is not None
                    else None
                ),
                "lookback_pts": None if atr_ticks is None else atr_ticks / 4.0,
                "lookback_ticks": atr_ticks,
                "history_pts": (
                    None if hist_atr_ticks is None else hist_atr_ticks / 4.0
                ),
                "overridden_by_history": bool(
                    self._active_manual_atr_pts() is not None
                    and hist_atr_ticks is not None
                ),
                "session_pts": (
                    None if session_atr_ticks is None
                    else session_atr_ticks / 4.0
                ),
                "session_bars": len(self._atr_trs),
                "tp1_ticks": tp1_ticks,
                "tp1_pts": None if tp1_ticks is None else tp1_ticks / 4.0,
                "tp1_dollars": (
                    None if tp1_ticks is None
                    else (tp1_ticks * TICK_CENTS) / 100.0
                ),
                "source": self._atr_source(),
                "history_days": len(self._atr_history),
                "warm": atr_warm,
                "min_atr5_pts": min_atr5 / 4.0,
            },
            "atr_5m_1h": self.atr_5m.snapshot(),
            "profile": {
                "poc": self.profile.poc / 4.0,
                "vah": self.profile.vah / 4.0,
                "val": self.profile.val / 4.0,
            }
            if self.profile.poc
            else None,
            "prior_day": self._prior_day_view(),
            "trade_levels": self._trade_levels(),
        }

    def _trade_levels(self) -> Optional[dict]:
        """Active entry / TP / stop / pyramid levels for the open position."""
        pos = self.position
        if not pos or pos.direction == 0:
            return None
        leg0 = pos.legs[0] if len(pos.legs) > 0 else None
        leg1 = pos.legs[1] if len(pos.legs) > 1 else None
        stop = None
        if leg0 and leg0.open:
            stop = leg0.stop / 4.0
        elif leg1 and leg1.open:
            stop = leg1.stop / 4.0
        tp1_open = bool(leg0 and leg0.open and leg0.target > 0)
        runner_open = bool(leg1 and leg1.open and leg1.kind == "opp" and leg1.target > 0)
        pyramid_open = bool(leg1 and leg1.open and leg1.kind == "pyramid")
        pyramid_trigger = None
        if self.strategy_mode == "xfa_breakout" and not pos.pyramid_done and pos.stop_ticks > 0:
            cfg = get_strategy_mode("xfa_breakout")
            off = int(round(pos.stop_ticks * float(cfg["pyramid_trigger_atr_mult"])))
            pyramid_trigger = (pos.entry_price + pos.direction * off) / 4.0
        return {
            "direction": "long" if pos.direction == 1 else "short",
            "entry": pos.entry_price / 4.0,
            "tp1": leg0.target / 4.0 if tp1_open else None,
            "tp1_open": tp1_open,
            "tp1_lots": max(1, int(leg0.qty)) if tp1_open else 0,
            "runner": leg1.target / 4.0 if runner_open else None,
            "runner_open": runner_open,
            "runner_lots": max(1, int(leg1.qty)) if runner_open else 0,
            "pyramid_open": pyramid_open,
            "pyramid_done": bool(pos.pyramid_done),
            "pyramid_entry": (
                leg1.entry_price / 4.0
                if pyramid_open and leg1 and leg1.entry_price is not None
                else None
            ),
            "pyramid_lots": max(1, int(leg1.qty)) if pyramid_open else 0,
            "pyramid_trigger": pyramid_trigger,
            "vwap_trail_armed": bool(pos.vwap_trail_armed),
            "lots": self.open_leg_count(),
            "stop": stop,
            "stop_open": stop is not None,
        }

    def set_runner_target(self, price_ticks: int) -> bool:
        """Update the open opposite-VA (runner) take-profit target."""
        pos = self.position
        if not pos or pos.direction == 0:
            return False
        if len(pos.legs) < 2 or not pos.legs[1].open:
            return False
        # Keep target on the profit side of entry
        if pos.direction == 1 and price_ticks <= pos.entry_price:
            return False
        if pos.direction == -1 and price_ticks >= pos.entry_price:
            return False
        pos.legs[1].target = int(price_ticks)
        pos.legs[1].kind = "opp"
        return True


# ============================================================================
# TopstepX / ProjectX Gateway API Client
# Docs: https://gateway.docs.projectx.com/
# ============================================================================

class TopstepClient:
    """Client for the TopstepX ProjectX Gateway REST API."""

    ORDER_TYPE_LIMIT = 1
    ORDER_TYPE_MARKET = 2
    ORDER_TYPE_STOP = 4
    ORDER_TYPE_TRAILING_STOP = 5
    SIDE_BID = 0  # buy
    SIDE_ASK = 1  # sell

    def __init__(
        self,
        user_name: str,
        api_key: str,
        base_url: str = TOPSTEP_BASE_URL,
        account_id: Optional[int] = None,
    ):
        self.user_name = user_name
        self.api_key = api_key
        self.account_id = account_id
        self.token: Optional[str] = None
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=30.0
        )

    def _headers(self) -> dict:
        if not self.token:
            raise TopstepAuthError(
                "Not authenticated — call authenticate() first"
            )
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "accept": "text/plain",
        }

    async def _post(
        self,
        path: str,
        payload: Optional[dict] = None,
        auth: bool = True,
    ) -> dict:
        headers = self._headers() if auth else None
        kwargs: dict = {}
        if headers is not None:
            kwargs["headers"] = headers
        if payload is not None:
            kwargs["json"] = payload

        response = await self.client.post(path, **kwargs)
        if response.status_code in (401, 403):
            raise TopstepAuthError(
                f"HTTP {response.status_code} on {path}"
            )
        if response.status_code >= 400:
            snippet = response.text[:200] if response.text else ""
            raise RuntimeError(
                f"HTTP {response.status_code} on {path}: {snippet}"
            )
        try:
            return response.json()
        except ValueError as e:
            snippet = response.text[:200] if response.text else ""
            raise RuntimeError(
                f"Invalid JSON from {path} (HTTP {response.status_code}): "
                f"{snippet}"
            ) from e

    async def authenticate(self) -> bool:
        """POST /api/Auth/loginKey — returns a JWT valid ~24h."""
        try:
            data = await self._post(
                "/api/Auth/loginKey",
                payload={"userName": self.user_name, "apiKey": self.api_key},
                auth=False,
            )
            if not data.get("success") or not data.get("token"):
                print(
                    f"Auth failed: errorCode={data.get('errorCode')} "
                    f"message={data.get('errorMessage')}"
                )
                return False

            self.token = data["token"]

            accounts = await self.search_accounts(only_active=True)
            tradeable = [a for a in accounts if a.get("canTrade", True)]
            if self.account_id is not None and not any(
                a.get("id") == self.account_id for a in tradeable
            ):
                print(
                    f"Pinned Topstep account {self.account_id} is not "
                    "tradeable; switching to an open account"
                )
                self.account_id = None
            if self.account_id is None:
                chosen = (
                    tradeable[0]
                    if tradeable
                    else (accounts[0] if accounts else None)
                )
                if chosen:
                    self.account_id = chosen["id"]
                    print(
                        f"Using Topstep account {self.account_id} "
                        f"({chosen.get('name')})"
                    )
                else:
                    print("Auth ok but no accounts found")
                    return False
            return True
        except Exception as e:
            print(f"Auth failed: {e}")
            return False

    async def validate_session(self) -> bool:
        """POST /api/Auth/validate — refresh token before 24h expiry."""
        try:
            data = await self._post("/api/Auth/validate")
        except TopstepAuthError:
            return False
        if data.get("success") and data.get("newToken"):
            self.token = data["newToken"]
            return True
        return bool(data.get("success"))

    async def session_healthy(self) -> bool:
        """Cheap auth probe using token validation."""
        try:
            return await self.validate_session()
        except Exception:
            return False

    async def search_accounts(self, only_active: bool = True) -> list[dict]:
        """POST /api/Account/search"""
        data = await self._post(
            "/api/Account/search",
            payload={"onlyActiveAccounts": only_active},
        )
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage") or "Account search failed"
            )
        return data.get("accounts") or []

    async def get_account(self) -> dict:
        accounts = await self.search_accounts(only_active=True)
        for acct in accounts:
            if self.account_id is None or acct.get("id") == self.account_id:
                return acct
        return accounts[0] if accounts else {"error": "No accounts"}

    async def search_open_positions(self) -> list[dict]:
        """POST /api/Position/searchOpen"""
        if self.account_id is None:
            raise RuntimeError("account_id is required")
        data = await self._post(
            "/api/Position/searchOpen",
            payload={"accountId": self.account_id},
        )
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage") or "Position search failed"
            )
        return data.get("positions") or []

    async def search_trades(
        self,
        start_timestamp: datetime,
        end_timestamp: Optional[datetime] = None,
    ) -> list[dict]:
        """POST /api/Trade/search — half-turn fills for the account."""
        if self.account_id is None:
            raise RuntimeError("account_id is required")
        payload = {
            "accountId": self.account_id,
            "startTimestamp": start_timestamp.isoformat(),
        }
        if end_timestamp is not None:
            payload["endTimestamp"] = end_timestamp.isoformat()
        data = await self._post("/api/Trade/search", payload=payload)
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage") or "Trade search failed"
            )
        return data.get("trades") or []

    async def search_open_orders(self) -> list[dict]:
        """POST /api/Order/searchOpen"""
        if self.account_id is None:
            raise RuntimeError("account_id is required")
        data = await self._post(
            "/api/Order/searchOpen",
            payload={"accountId": self.account_id},
        )
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage") or "Open order search failed"
            )
        return data.get("orders") or []

    async def place_order(
        self,
        contract_id: str,
        side: int,
        size: int,
        order_type: int = ORDER_TYPE_MARKET,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        custom_tag: Optional[str] = None,
    ) -> dict:
        """POST /api/Order/place"""
        payload = {
            "accountId": self.account_id,
            "contractId": contract_id,
            "type": order_type,
            "side": side,
            "size": size,
            "limitPrice": limit_price,
            "stopPrice": stop_price,
            "trailPrice": None,
            "customTag": custom_tag,
        }
        return await self._post("/api/Order/place", payload=payload)

    async def cancel_order(self, order_id: int) -> dict:
        """POST /api/Order/cancel"""
        return await self._post(
            "/api/Order/cancel",
            payload={"accountId": self.account_id, "orderId": order_id},
        )

    async def modify_order(
        self,
        order_id: int,
        size: Optional[int] = None,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
    ) -> dict:
        """POST /api/Order/modify"""
        payload = {
            "accountId": self.account_id,
            "orderId": order_id,
            "size": size,
            "limitPrice": limit_price,
            "stopPrice": stop_price,
            "trailPrice": None,
        }
        return await self._post("/api/Order/modify", payload=payload)

    async def cancel_open_orders(
        self, contract_id: Optional[str] = None
    ) -> list[dict]:
        """Cancel all open orders, optionally filtered to one contract."""
        cancelled = []
        for order in await self.search_open_orders():
            if contract_id and order.get("contractId") != contract_id:
                continue
            order_id = order.get("id")
            if order_id is None:
                continue
            result = await self.cancel_order(order_id)
            cancelled.append({"orderId": order_id, **result})
        return cancelled

    async def place_exit_brackets(
        self,
        contract_id: str,
        direction: str,
        legs: list[dict],
    ) -> dict:
        """Place stop (all lots), TP1 limit, and optional runner limit."""
        if not legs:
            raise RuntimeError("Exit brackets require at least a TP1 leg")

        exit_side = self.SIDE_ASK if direction == "long" else self.SIDE_BID
        raw_tp1 = int(legs[0].get("target") or 0)
        tp1_px = raw_tp1 / 4.0 if raw_tp1 > 0 else None
        stop_px = legs[0]["stop"] / 4.0
        tp1_qty = max(1, int(legs[0].get("qty") or TP1_LOTS))
        runner_qty = 0
        opp_px = None
        if len(legs) >= 2:
            runner_qty = max(0, int(legs[1].get("qty") or 0))
            raw_opp = int(legs[1].get("target") or 0)
            if runner_qty > 0 and raw_opp > 0:
                opp_px = raw_opp / 4.0
        stop_qty = tp1_qty + runner_qty

        # Place protective stop first
        stop = await self.place_order(
            contract_id=contract_id,
            side=exit_side,
            size=stop_qty,
            order_type=self.ORDER_TYPE_STOP,
            stop_price=stop_px,
            custom_tag=f"stop-{uuid.uuid4().hex[:10]}",
        )
        tp1 = None
        if tp1_px is not None:
            tp1 = await self.place_order(
                contract_id=contract_id,
                side=exit_side,
                size=tp1_qty,
                order_type=self.ORDER_TYPE_LIMIT,
                limit_price=tp1_px,
                custom_tag=f"tp1-{uuid.uuid4().hex[:10]}",
            )
        opp = None
        if runner_qty > 0 and opp_px is not None:
            opp = await self.place_order(
                contract_id=contract_id,
                side=exit_side,
                size=runner_qty,
                order_type=self.ORDER_TYPE_LIMIT,
                limit_price=opp_px,
                custom_tag=f"opp-{uuid.uuid4().hex[:10]}",
            )
        return {
            "tp1": tp1,
            "opp": opp,
            "stop": stop,
            "sizes": {
                "tp1": tp1_qty if tp1_px is not None else 0,
                "runner": runner_qty if opp_px is not None else 0,
                "stop": stop_qty,
            },
            "prices": {"tp1": tp1_px, "runner": opp_px, "stop": stop_px},
        }

    async def close_contract(self, contract_id: str) -> dict:
        """POST /api/Position/closeContract — flatten one contract."""
        return await self._post(
            "/api/Position/closeContract",
            payload={
                "accountId": self.account_id,
                "contractId": contract_id,
            },
        )

    async def partial_close_contract(self, contract_id: str, size: int) -> dict:
        """POST /api/Position/partialCloseContract"""
        return await self._post(
            "/api/Position/partialCloseContract",
            payload={
                "accountId": self.account_id,
                "contractId": contract_id,
                "size": size,
            },
        )

    async def search_contracts(
        self, search_text: str, live: bool = False
    ) -> list[dict]:
        """POST /api/Contract/search"""
        data = await self._post(
            "/api/Contract/search",
            payload={"searchText": search_text, "live": live},
        )
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage") or "Contract search failed"
            )
        return data.get("contracts") or []

    async def retrieve_bars(
        self,
        contract_id: str,
        start_time: datetime,
        end_time: datetime,
        unit: int = 1,
        unit_number: int = 1,
        limit: int = 20000,
        live: Optional[bool] = None,
        include_partial_bar: bool = True,
    ) -> list[dict]:
        """POST /api/History/retrieveBars (max 20,000 bars per request)."""
        if live is None:
            live = TOPSTEP_CONTRACT_LIVE
        data = await self._post(
            "/api/History/retrieveBars",
            payload={
                "contractId": contract_id,
                "live": live,
                "startTime": start_time.isoformat(),
                "endTime": end_time.isoformat(),
                "unit": unit,
                "unitNumber": unit_number,
                "limit": limit,
                "includePartialBar": include_partial_bar,
            },
        )
        if not data.get("success"):
            raise RuntimeError(
                data.get("errorMessage")
                or f"retrieveBars failed (errorCode={data.get('errorCode')})"
            )
        return data.get("bars") or []

    async def resolve_contract(
        self,
        contract_id: Optional[str] = None,
        search_text: str = "MNQ",
        live: bool = False,
    ) -> dict:
        """Resolve an explicit contract id or the active front-month match."""
        if contract_id:
            data = await self._post(
                "/api/Contract/searchById",
                payload={"contractId": contract_id},
            )
            if data.get("success") and data.get("contract"):
                return data["contract"]
            raise RuntimeError(f"Contract not found: {contract_id}")

        contracts = await self.search_contracts(search_text, live=live)
        if not contracts and live:
            # Practice accounts often only resolve with live=false
            contracts = await self.search_contracts(search_text, live=False)

        needle = search_text.upper()
        preferred = [
            c
            for c in contracts
            if c.get("activeContract")
            and (
                needle in str(c.get("name", "")).upper()
                or needle in str(c.get("symbolId", "")).upper()
                or needle in str(c.get("id", "")).upper()
            )
        ]
        if not preferred:
            preferred = [c for c in contracts if c.get("activeContract")]
        if not preferred and contracts:
            preferred = contracts
        if not preferred:
            raise RuntimeError(f"No contracts found for search '{search_text}'")
        return preferred[0]

    async def execute_strategy_action(
        self, action: dict, contract_id: str, enable_orders: bool = True
    ) -> Optional[dict]:
        """Map engine enter/exit actions onto Topstep endpoints."""
        kind = action.get("action")
        if kind not in ("enter", "exit", "pyramid_add"):
            return None

        if not enable_orders:
            return {
                "skipped": True,
                "reason": "TOPSTEP_ENABLE_ORDERS=false",
                "action": kind,
            }

        if kind in ("enter", "pyramid_add"):
            side = (
                self.SIDE_BID
                if action.get("direction") == "long"
                else self.SIDE_ASK
            )
            size = max(1, int(action.get("quantity") or LOTS))
            prefix = "pyr" if kind == "pyramid_add" else "enter"
            result = await self.place_order(
                contract_id=contract_id,
                side=side,
                size=size,
                order_type=self.ORDER_TYPE_MARKET,
                custom_tag=f"{prefix}-{uuid.uuid4().hex[:12]}",
            )
            return {"action": kind, "broker": result}

        # Exit one strategy leg (scaled qty) via partial close when possible.
        size = max(1, int(action.get("quantity") or 1))
        reason = action.get("reason")
        if reason in ("session_close", "manual_close", "daily_profit_cap"):
            result = await self.close_contract(contract_id)
            return {"action": "exit", "broker": result, "mode": "closeContract"}

        result = await self.partial_close_contract(contract_id, size=size)
        # A failed scale-out must not flatten the runner that is still working.
        return {"action": "exit", "broker": result, "mode": "partialClose"}

    async def close_all_positions(self) -> dict:
        """Cancel open orders, then close every open contract position."""
        cancelled = []
        closed = []

        for order in await self.search_open_orders():
            order_id = order.get("id")
            if order_id is None:
                continue
            result = await self.cancel_order(order_id)
            cancelled.append({"orderId": order_id, **result})

        for position in await self.search_open_positions():
            contract_id = position.get("contractId")
            if not contract_id:
                continue
            result = await self.close_contract(contract_id)
            closed.append({
                "contractId": contract_id,
                "size": position.get("size"),
                "type": position.get("type"),
                **result,
            })

        return {
            "success": (
                all(r.get("success", False) for r in closed) if closed else True
            ),
            "accountId": self.account_id,
            "cancelledOrders": cancelled,
            "closedPositions": closed,
        }

    async def close(self):
        await self.client.aclose()


# ============================================================================
# Connection Manager
# ============================================================================

def combine_start_balance(name: str) -> Optional[float]:
    """Parse a Topstep combine size from the account name (50KTC… → 50000)."""
    if not name:
        return None
    digits: list[str] = []
    for ch in name:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    after = name[len(digits):len(digits) + 1]
    if after in ("K", "k"):
        return float("".join(digits)) * 1000.0
    return None


def combine_balance_marks(
    trades: list[dict],
    start_balance: float,
    today,
) -> tuple[float, float]:
    """Return (highest prior close, realized balance at the start of today).

    Today's fills do not move either mark. The prior-close mark is
    max(starting balance, highest end-of-day close before today).
    """
    balance = float(start_balance)
    best = balance
    day_open = balance
    ordered = sorted(trades, key=lambda t: t.get("creationTimestamp") or "")
    for trade in ordered:
        if trade.get("voided"):
            continue
        stamp = trade.get("creationTimestamp")
        if not stamp:
            continue
        ts = datetime.fromisoformat(stamp)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        day = ts.astimezone(EASTERN).date()
        pnl = float(trade.get("profitAndLoss") or 0.0)
        fees = float(trade.get("fees") or 0.0)
        comm = float(trade.get("commissions") or 0.0)
        balance += pnl - fees - comm
        if day < today:
            day_open = balance
            if balance > best:
                best = balance
    return best, day_open


def topstep_day_realized(trades: list[dict], day) -> float:
    """Realized account P&L for one Eastern date from Topstep fills.

    Closing fills carry profitAndLoss. Fees and commissions are on every
    fill, including entries, and are part of the cash result.
    """
    total = 0.0
    for trade in trades:
        if trade.get("voided"):
            continue
        stamp = trade.get("creationTimestamp")
        if not stamp:
            continue
        ts = datetime.fromisoformat(stamp)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts.astimezone(EASTERN).date() != day:
            continue
        pnl = trade.get("profitAndLoss")
        fees = float(trade.get("fees") or 0.0)
        comm = float(trade.get("commissions") or 0.0)
        if pnl is not None:
            total += float(pnl)
        total -= fees + comm
    return total


def _broker_signed_size(position: Optional[dict]) -> int:
    """Map Topstep position type/size to signed contracts (long +, short -)."""
    if not position:
        return 0
    size = int(position.get("size") or 0)
    if size <= 0:
        return 0
    ptype = int(position.get("type") or 0)
    if ptype == 2:  # Short
        return -size
    if ptype == 1:  # Long
        return size
    return size


def _flatten_broker_log(result: dict) -> dict:
    """Flatten nested broker payloads for one-line log fields."""
    broker = result.get("broker") or {}
    return {
        "action": result.get("action"),
        "mode": result.get("mode"),
        "skipped": result.get("skipped"),
        "reason": result.get("reason"),
        "success": broker.get("success", result.get("success")),
        "orderId": broker.get("orderId"),
        "errorCode": broker.get("errorCode"),
        "errorMessage": broker.get("errorMessage"),
    }


def _sessions_from_manifest(
    manifest_path: Path,
    dataset: str = "",
    instrument: Optional[str] = None,
) -> list[dict]:
    if not manifest_path.exists():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    man_inst = str(manifest.get("instrument") or "mnq").lower()
    if instrument and man_inst != instrument.lower():
        return []
    root = manifest_path.parent
    sessions = []
    for row in manifest.get("sessions", []):
        sessions.append({
            "date": row.get("date_eastern"),
            "file": row.get("file"),
            "records": row.get("ticks") or row.get("records"),
            "session_class": row.get("session_class"),
            "include_in_primary": row.get("include_in_primary", False),
            "low": row.get("px_lo") or row.get("low"),
            "high": row.get("px_hi") or row.get("high"),
            "note": row.get("note") or "",
            "dataset": dataset or root.name,
            "instrument": man_inst,
            "sessions_dir": str(root),
        })
    return sessions


def list_sessions(
    sessions_dir: Path = SESSIONS_DIR,
    instrument: Optional[str] = None,
) -> list[dict]:
    """Load session metadata from legacy dir + output/datasets manifests."""
    sessions: list[dict] = []
    # Legacy single folder
    sessions.extend(
        _sessions_from_manifest(
            sessions_dir / "manifest.json",
            dataset=sessions_dir.name,
            instrument=instrument,
        )
    )
    if DATASETS_DIR.exists():
        for man in sorted(DATASETS_DIR.glob("*/manifest.json")):
            sessions.extend(
                _sessions_from_manifest(
                    man,
                    dataset=man.parent.name,
                    instrument=instrument,
                )
            )
    # Prefer newest dataset for duplicate dates
    by_date: dict[str, dict] = {}
    for row in sessions:
        d = row.get("date") or ""
        if not d:
            continue
        prev = by_date.get(d)
        if prev is None or (row.get("dataset") or "") >= (prev.get("dataset") or ""):
            by_date[d] = row
    out = list(by_date.values())
    out.sort(key=lambda s: s["date"] or "", reverse=True)
    return out


def resolve_session_file(
    session_date: str,
    sessions_dir: Optional[Path] = None,
    instrument: Optional[str] = None,
) -> Path:
    """Resolve a session date to its .npz/.npy path."""
    for row in list_sessions(instrument=instrument or INSTRUMENT):
        if row["date"] != session_date:
            continue
        root = Path(row.get("sessions_dir") or sessions_dir or SESSIONS_DIR)
        path = root / row["file"]
        if path.exists():
            return path
        # allow .npy alias
        alt = root / f"{session_date}.npy"
        if alt.exists():
            return alt
        raise FileNotFoundError(f"Session file missing: {path}")
    if sessions_dir is None:
        sessions_dir = SESSIONS_DIR
    path = sessions_dir / f"{session_date}.npz"
    if path.exists():
        return path
    path = sessions_dir / f"{session_date}.npy"
    if path.exists():
        return path
    raise FileNotFoundError(f"No session found for {session_date}")


class ConnectionManager:
    """Manages WebSocket connections and strategy execution."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self.engine: Optional[KTwoLot60Engine] = None
        self.topstep: Optional[TopstepClient] = None
        self.running = False
        self.test_mode = True
        self.mode = "test"
        self.replay_task: Optional[asyncio.Task] = None
        self.shadow_replay: Optional[dict] = None
        self.contract_id: Optional[str] = None
        self.market_hub: Optional[TopstepMarketHub] = None
        self.value_area = DevelopingValueArea()
        self._live_queue: Optional[asyncio.Queue] = None
        self.tick_store: Optional[LiveTickStore] = None
        self.diag: Optional[LiveDiagLog] = None
        self.broker_snapshot: dict = {
            "size": 0,
            "signed_size": 0,
            "average_price": None,
            "contract_id": None,
            "synced_at": None,
            "desync": False,
            "note": None,
        }
        self._last_broker_sync = 0.0
        self.topstep_session: dict = {
            "state": "unknown",  # unknown | ok | lost | reclaiming
            "message": None,
            "reason": None,
            "updated_at": None,
        }
        self._reclaiming_session = False
        self._last_reclaim_attempt = 0.0
        self._last_session_health = 0.0
        # Working broker exit orders for the open live trade
        self.working_exits: dict = {
            "tp1": None,
            "opp": None,
            "stop": None,
        }
        # Topstep combine drawdown: basis is start or highest prior EOD close.
        self._dd_basis: Optional[float] = None
        self._dd_day_open: Optional[float] = None
        self._dd_start: Optional[float] = None
        self._dd_basis_day = None
        self._dd_cash: Optional[float] = None
        self._dd_close_max: float = 0.0
        self._dd_day_max: float = 0.0
        self._dd_max_day = None
        self._topstep_day_pnl: Optional[float] = None
        self._topstep_day_pnl_day = None
        self._last_live_tick_flush = 0.0
        self._live_ticks_saved = 0
        self._live_last_tick_at: Optional[str] = None
        # Always-on background tick collector (runs while main.py is up and
        # CME futures are open, yielding only while live strategy owns the hub).
        self._bg_collector_task: Optional[asyncio.Task] = None
        self._bg_collector_stop: Optional[asyncio.Event] = None
        self._bg_collector_wake: Optional[asyncio.Event] = None
        self._bg_collector_idle: Optional[asyncio.Event] = None
        self._bg_collector_paused = False
        self._suppress_bg_resume = False
        self._bg_queue: Optional[asyncio.Queue] = None
        self._bg_collector_status: dict = {
            "state": "idle",
            "collecting": False,
            "instrument": INSTRUMENT,
            "contract_id": None,
            "ticks_saved": 0,
            "last_tick_at": None,
            "error": None,
        }
        self.bg_atr_5m = RollingFiveMinAtrTracker()
        self._bg_atr_5m_instrument: str = INSTRUMENT

    def _clear_working_exits(self):
        self.working_exits = {"tp1": None, "opp": None, "stop": None}

    @staticmethod
    def _order_id_from_result(result: Optional[dict]) -> Optional[int]:
        if not result or not result.get("success"):
            return None
        oid = result.get("orderId")
        if oid is None:
            oid = (result.get("order") or {}).get("id")
        return int(oid) if oid is not None else None

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        dead = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                dead.append(connection)
        for connection in dead:
            self.disconnect(connection)

    async def _replace_topstep_client(self) -> TopstepClient:
        """Close any prior TopstepClient and create a fresh one."""
        if self.topstep is not None:
            try:
                await self.topstep.close()
            except Exception:
                pass
            self.topstep = None

        self.topstep = TopstepClient(
            user_name=TOPSTEP_USERNAME,
            api_key=TOPSTEP_API_KEY,
            base_url=TOPSTEP_BASE_URL,
            account_id=TOPSTEP_ACCOUNT_ID,
        )
        return self.topstep

    async def start_strategy(
        self,
        mode: str = "test",
        session_date: Optional[str] = None,
        speed: Union[str, float] = 50,
        test_mode: Optional[bool] = None,
        strategy_mode: Optional[str] = None,
    ):
        """Start the strategy engine in test, replay, or live mode."""
        # Backward compatible with older clients that only sent test_mode
        if test_mode is not None and mode == "test":
            mode = "test" if test_mode else "live"

        if mode not in ("test", "replay", "live"):
            raise ValueError(f"Unknown mode: {mode}")
        if mode == "replay" and not session_date:
            raise ValueError("session_date is required for replay mode")

        if strategy_mode:
            apply_strategy_mode(strategy_mode)

        if mode == "live":
            await self.stop_async(resume_bg=False)
            await self._pause_bg_tick_collector()
            self._suppress_bg_resume = False
        else:
            await self.stop_async(resume_bg=True)

        try:
            self.diag = LiveDiagLog() if mode == "live" else None
            log_path = None
            if self.diag:
                log_path = self.diag.open_day()
                self.diag.info("mode", mode=mode, strategy_mode=STRATEGY_MODE)

            self.engine = KTwoLot60Engine(diag=self.diag, strategy_mode=STRATEGY_MODE)
            self.shadow_replay = None
            self.running = True
            self.mode = mode
            self.test_mode = mode != "live"
            if self.diag and log_path:
                self.diag.info("engine_start", log_file=str(log_path))
                await self.broadcast({
                    "type": "status",
                    "message": f"Live diag log: {log_path}",
                })

            if mode == "live":
                if not TOPSTEP_USERNAME or not TOPSTEP_API_KEY:
                    self.running = False
                    raise RuntimeError(
                        "Live mode requires TOPSTEP_USERNAME and TOPSTEP_API_KEY "
                        "in .env"
                    )
                client = await self._replace_topstep_client()
                ok = await client.authenticate()
                if not ok:
                    self.running = False
                    raise RuntimeError("TopstepX authentication failed")

            self.replay_task = asyncio.create_task(
                self._market_data_loop(mode, session_date=session_date, speed=speed)
            )
            if mode == "live":
                await self._broadcast_bg_collector_status()
        except Exception:
            self.running = False
            if mode == "live":
                self._resume_bg_tick_collector()
            raise

    async def ensure_topstep(self) -> TopstepClient:
        """Authenticate a Topstep client even when not running live."""
        if self.topstep and self.topstep.token:
            return self.topstep
        if not TOPSTEP_USERNAME or not TOPSTEP_API_KEY:
            raise RuntimeError(
                "TOPSTEP_USERNAME and TOPSTEP_API_KEY are required in .env"
            )
        client = await self._replace_topstep_client()
        ok = await client.authenticate()
        if not ok:
            raise RuntimeError("TopstepX authentication failed")
        return client

    def _engine_status_with_broker(self) -> Optional[dict]:
        if not self.engine:
            return None
        status = self.engine.get_status()
        if self.mode == "live":
            status["atr_5m_1h"] = self.engine.atr_5m.snapshot(
                now=datetime.now(EASTERN)
            )
        status["broker"] = dict(self.broker_snapshot)
        status["topstep_session"] = dict(self.topstep_session)
        status["working_exits"] = {
            "tp1": self.working_exits.get("tp1"),
            "opp": self.working_exits.get("opp"),
            "stop": self.working_exits.get("stop"),
        }
        self._apply_combine_drawdown(status)
        self._apply_topstep_day_pnl(status)
        return status

    def _apply_topstep_day_pnl(self, status: dict) -> None:
        """Show today's Topstep cash P&L after a restart clears the engine."""
        if self.mode != "live" or self._topstep_day_pnl is None:
            return
        unreal = float(status.get("unrealized_pnl") or 0.0)
        status["realized_pnl"] = round(self._topstep_day_pnl, 2)
        status["daily_pnl"] = round(self._topstep_day_pnl + unreal, 2)
        status["pnl_source"] = "topstep"

    def _apply_combine_drawdown(self, status: dict) -> None:
        """Realized drawdowns: from today's open, and from the prior-close high."""
        if (
            self.mode != "live"
            or self._dd_basis is None
            or self._dd_day_open is None
            or self._dd_cash is None
        ):
            return
        day_dd = max(0.0, self._dd_day_open - self._dd_cash)
        close_dd = max(0.0, self._dd_basis - self._dd_cash)
        today = datetime.now(EASTERN).date()
        if self._dd_max_day != today:
            self._dd_day_max = 0.0
            self._dd_close_max = 0.0
            self._dd_max_day = today
        if day_dd > self._dd_day_max:
            self._dd_day_max = day_dd
        if close_dd > self._dd_close_max:
            self._dd_close_max = close_dd
        status["max_drawdown"] = round(self._dd_day_max, 2)
        status["close_drawdown"] = round(self._dd_close_max, 2)
        status["drawdown"] = {
            "day_open": round(self._dd_day_open, 2),
            "day": round(day_dd, 2),
            "day_max": round(self._dd_day_max, 2),
            "basis": round(self._dd_basis, 2),
            "close": round(close_dd, 2),
            "close_max": round(self._dd_close_max, 2),
            "cash": round(self._dd_cash, 2),
        }

    async def refresh_combine_basis(self) -> None:
        """Load starting balance and the highest prior daily close."""
        if not self.topstep or self.mode != "live":
            return
        try:
            acct = await self.topstep.get_account()
            start = combine_start_balance(str(acct.get("name") or ""))
            if start is None or acct.get("balance") is None:
                return
            today = datetime.now(EASTERN).date()
            if self._dd_basis is None or self._dd_basis_day != today:
                trades = await self.topstep.search_trades(
                    datetime.now(timezone.utc) - timedelta(days=400)
                )
                basis, day_open = combine_balance_marks(trades, start, today)
                self._dd_start = start
                self._dd_basis = basis
                self._dd_day_open = day_open
                self._dd_basis_day = today
                self._dd_day_max = 0.0
                self._dd_close_max = 0.0
                self._dd_max_day = None
            self._dd_cash = float(acct["balance"])
        except Exception as e:
            if self.diag:
                self.diag.info("combine_dd_error", error=str(e))

    async def refresh_topstep_day_pnl(self) -> None:
        """Pull today's realized P&L from Topstep fills."""
        if not self.topstep or self.mode != "live":
            return
        try:
            today = datetime.now(EASTERN).date()
            start = datetime.combine(today, clock(0, 0), tzinfo=EASTERN)
            trades = await self.topstep.search_trades(start)
            self._topstep_day_pnl = topstep_day_realized(trades, today)
            self._topstep_day_pnl_day = today
            if self.diag:
                self.diag.info(
                    "topstep_day_pnl",
                    pnl=round(self._topstep_day_pnl, 2),
                    fills=len(trades),
                )
        except Exception as e:
            if self.diag:
                self.diag.info("topstep_day_pnl_error", error=str(e))

    async def cancel_working_and_open_orders(
        self, reason: str = "cleanup"
    ) -> list[dict]:
        """Cancel tracked exit orders and any other open orders on contract."""
        if not self.topstep:
            return []
        cancelled = []
        try:
            cancelled = await self.topstep.cancel_open_orders(self.contract_id)
        except Exception as e:
            if self.diag:
                self.diag.info("cancel_orders_error", error=str(e), reason=reason)
        self._clear_working_exits()
        if self.diag:
            self.diag.info(
                "cancel_orders",
                reason=reason,
                count=len(cancelled),
            )
        return cancelled

    async def place_live_exit_brackets(
        self, enter_action: dict
    ) -> Optional[dict]:
        """After a filled entry, rest stop + TP1 + runner limits."""
        if not self.topstep or not self.contract_id:
            return None
        if not TOPSTEP_ENABLE_ORDERS:
            return {"skipped": True, "reason": "TOPSTEP_ENABLE_ORDERS=false"}

        legs = enter_action.get("legs") or []

        # Re-anchor targets/stop to actual broker fill price if available
        try:
            pos = await self._broker_position_for_contract()
            if pos and pos.get("averagePrice") is not None and self.engine:
                fill_ticks = price_to_ticks(float(pos["averagePrice"]))
                updated_legs = self.engine.sync_entry_fill_price(fill_ticks)
                if updated_legs:
                    legs = updated_legs
        except Exception:
            pass

        brackets = await self.topstep.place_exit_brackets(
            contract_id=self.contract_id,
            direction=enter_action.get("direction") or "long",
            legs=legs,
        )
        self.working_exits = {
            "tp1": self._order_id_from_result(brackets.get("tp1")),
            "opp": self._order_id_from_result(brackets.get("opp")),
            "stop": self._order_id_from_result(brackets.get("stop")),
        }
        if self.diag:
            self.diag.info(
                "exit_brackets",
                tp1=self.working_exits["tp1"],
                opp=self.working_exits["opp"],
                stop=self.working_exits["stop"],
                prices=brackets.get("prices"),
            )
        await self.broadcast({
            "type": "broker",
            "data": {"action": "brackets", **brackets},
        })

        # Never leave a live position open without a working stop-loss
        if self.working_exits["stop"] is None:
            if self.diag:
                self.diag.info(
                    "stop_placement_failed",
                    stop_result=brackets.get("stop"),
                )
            await self.broadcast({
                "type": "status",
                "message": (
                    "CRITICAL: Stop-loss order failed — flattening position"
                ),
            })
            await self.cancel_working_and_open_orders(
                reason="stop_placement_failed"
            )
            await self.topstep.close_contract(self.contract_id)
            if self.engine and self.engine.position:
                mark = (
                    self.engine.mark_price
                    or self.engine.prev_price
                    or self.engine.position.entry_price
                )
                actions = self.engine._close_all(
                    "stop_placement_failed", mark, datetime.now(EASTERN)
                )
                for act in actions:
                    await self.broadcast({"type": "action", "data": act})
            return brackets

        return brackets

    async def on_single_leg_filled_broker(self, leg_key: str = "tp1"):
        """After one leg closes, shrink stop to remaining qty; BE@TP1 moves stop."""
        self.working_exits[leg_key] = None
        stop_id = self.working_exits.get("stop")
        if not stop_id or not self.topstep or not TOPSTEP_ENABLE_ORDERS:
            return
        remain = (
            self.engine.remaining_stop_qty()
            if self.engine
            else max(1, LOTS - TP1_LOTS)
        )
        if remain <= 0:
            return
        stop_price = None
        if MOVE_BE and leg_key == "tp1" and self.engine:
            self.engine.apply_breakeven_stops()
            if self.engine.position:
                stop_price = self.engine.position.entry_price / 4.0
        try:
            result = await self.topstep.modify_order(
                stop_id, size=remain, stop_price=stop_price
            )
            if self.diag:
                self.diag.info(
                    "stop_resize",
                    orderId=stop_id,
                    size=remain,
                    stopPrice=stop_price,
                    move_be=bool(stop_price is not None),
                    success=result.get("success"),
                    errorCode=result.get("errorCode"),
                )
            await self.broadcast({
                "type": "broker",
                "data": {
                    "action": "stop_resize",
                    "broker": result,
                    "size": remain,
                    "stopPrice": stop_price,
                },
            })
        except Exception as e:
            if self.diag:
                self.diag.info("stop_resize_error", error=str(e))

    async def update_live_stop_order(
        self,
        stop_ticks: int,
        *,
        size: Optional[int] = None,
        reason: str = "trail",
    ) -> Optional[dict]:
        """Modify the working broker stop order (BE, VWAP trail, or pyramid resize)."""
        stop_id = self.working_exits.get("stop")
        if not stop_id or not self.topstep or not TOPSTEP_ENABLE_ORDERS:
            return None
        stop_price = round(int(stop_ticks) / 4.0, 2)
        try:
            result = await self.topstep.modify_order(
                stop_id,
                size=size,
                stop_price=stop_price,
            )
            if self.diag:
                self.diag.info(
                    "stop_update",
                    reason=reason,
                    orderId=stop_id,
                    size=size,
                    stopPrice=stop_price,
                    success=result.get("success"),
                    errorCode=result.get("errorCode"),
                )
            await self.broadcast({
                "type": "broker",
                "data": {
                    "action": "stop_update",
                    "reason": reason,
                    "broker": result,
                    "size": size,
                    "stopPrice": stop_price,
                },
            })
            return result
        except Exception as e:
            if self.diag:
                self.diag.info("stop_update_error", reason=reason, error=str(e))
            return None

    def set_entries_paused(self, paused: bool) -> dict:
        """Block or allow new entries. Arming, exits, and the feed keep running."""
        if not self.engine:
            raise RuntimeError("Strategy is not running")
        self.engine.entries_paused = bool(paused)
        if self.diag:
            self.diag.info(
                "entries_paused",
                paused=self.engine.entries_paused,
            )
        return {
            "success": True,
            "entries_paused": self.engine.entries_paused,
            "status": self._engine_status_with_broker(),
        }

    def get_cvd_filters(self) -> dict:
        snap = None
        if self.engine:
            snap = self.engine.cvd.snapshot(
                0, slope_secs=CVD_SLOPE_SECS, div_secs=CVD_DIV_SECS
            )
        return {
            "success": True,
            "slope_filter": CVD_SLOPE_FILTER,
            "div_filter": CVD_DIV_FILTER,
            "slope_secs": CVD_SLOPE_SECS,
            "div_secs": CVD_DIV_SECS,
            "samples": snap.samples if snap else 0,
            "ready": snap.ready if snap else False,
            "cvd": snap.cvd if snap else 0,
            "slope": snap.slope if snap else 0.0,
            "status": self._engine_status_with_broker(),
        }

    def set_cvd_filters(
        self,
        *,
        slope_filter: Optional[bool] = None,
        div_filter: Optional[bool] = None,
        slope_secs: Optional[int] = None,
        div_secs: Optional[int] = None,
    ) -> dict:
        global CVD_SLOPE_FILTER, CVD_DIV_FILTER, CVD_SLOPE_SECS, CVD_DIV_SECS
        if slope_filter is not None:
            CVD_SLOPE_FILTER = bool(slope_filter)
        if div_filter is not None:
            CVD_DIV_FILTER = bool(div_filter)
        if slope_secs is not None:
            CVD_SLOPE_SECS = max(30, min(3600, int(slope_secs)))
        if div_secs is not None:
            CVD_DIV_SECS = max(30, min(3600, int(div_secs)))
        return self.get_cvd_filters()

    def set_atr_lookback(self, atr_pts: Optional[float]) -> dict:
        """Persist manual 5d ATR (pts) and apply to the live engine if running."""
        if self.engine:
            info = self.engine.set_manual_atr_pts(atr_pts)
            _apply_size_scale(SIZE_SCALE)
            status = self._engine_status_with_broker()
            return {
                "success": True,
                **info,
                "champion": instrument_status(
                    atr_ticks=self.engine._lookback_atr_ticks()
                ),
                "status": status,
            }

        # No engine yet — write same-day manual file; atr_daily.json still wins
        if atr_pts is None:
            saved = None
        else:
            pts = float(atr_pts)
            if pts <= 0:
                raise ValueError("atr_pts must be > 0")
            saved = pts
        saved_day = _write_manual_atr_entry(saved)
        hist_ticks, hist_days = _read_history_atr_ticks()
        if hist_ticks is not None:
            eff_ticks = hist_ticks
            source = "history"
        elif saved is not None:
            eff_ticks = int(round(saved * 4.0))
            source = "manual"
        else:
            eff_ticks = None
            source = "none"
        tp1 = None
        if eff_ticks is not None and ATR_MULT > 0:
            raw = int(round(eff_ticks * ATR_MULT))
            tp1 = max(TP1_MIN_TICKS, min(TP1_MAX_TICKS, raw))
        _apply_size_scale(SIZE_SCALE)
        return {
            "success": True,
            "atr_pts": saved,
            "manual_pts": saved,
            "manual_date": saved_day,
            "history_pts": None if hist_ticks is None else hist_ticks / 4.0,
            "history_days": hist_days,
            "lookback_pts": None if eff_ticks is None else eff_ticks / 4.0,
            "overridden_by_history": bool(saved is not None and hist_ticks is not None),
            "tp1_ticks": tp1,
            "tp1_pts": None if tp1 is None else tp1 / 4.0,
            "source": source,
            "warm": eff_ticks is not None,
            "champion": instrument_status(),
            "status": None,
        }

    def get_prior_session(self) -> dict:
        today = datetime.now(EASTERN).date().isoformat()
        engine_open = None
        if self.engine and self.engine._rth_open is not None:
            engine_open = self.engine._rth_open / 4.0
        view = prior_day_status(today, INSTRUMENT, engine_open)
        status = self._engine_status_with_broker() if self.engine else None
        return {"success": True, **view, "status": status}

    def set_prior_session(
        self,
        vah: Optional[float],
        val: Optional[float],
        high: Optional[float],
        low: Optional[float],
        clear: bool = False,
    ) -> dict:
        """Manual prior-day levels for a morning the bot was off at the close."""
        if clear or vah is None or val is None or high is None or low is None:
            if clear or all(v is None for v in (vah, val, high, low)):
                if PRIOR_SESSION_PATH.exists():
                    PRIOR_SESSION_PATH.unlink()
                if self.engine:
                    self.engine._prior_saved_date = None
                return self.get_prior_session()
            raise ValueError("Enter VAH, VAL, high, and low")
        levels = _prior_levels({
            "vah": vah,
            "val": val,
            "high": high,
            "low": low,
        })
        if levels is None or not (
            levels["high"] >= levels["vah"] >= levels["val"] >= levels["low"]
        ):
            raise ValueError("Need high ≥ VAH ≥ VAL ≥ low, all above 0")
        today = datetime.now(EASTERN).date()
        _write_prior_session({
            "session_date": previous_weekday(today).isoformat(),
            "source": "manual",
            **levels,
        })
        if self.engine:
            self.engine._prior_saved_date = None
        return self.get_prior_session()

    def get_atr_lookback(self) -> dict:
        if self.engine:
            st = self.engine.get_status()
            atr = st.get("atr") or {}
            return {"success": True, **atr, "status": st}
        hist_ticks, hist_days = _read_history_atr_ticks()
        manual, manual_date = _read_manual_atr_entry()
        if hist_ticks is not None:
            eff_ticks = hist_ticks
            source = "history"
        elif manual is not None:
            eff_ticks = int(round(manual * 4.0))
            source = "manual"
        else:
            eff_ticks = None
            source = "none"
        tp1 = None
        if eff_ticks is not None and ATR_MULT > 0:
            raw = int(round(eff_ticks * ATR_MULT))
            tp1 = max(TP1_MIN_TICKS, min(TP1_MAX_TICKS, raw))
        return {
            "success": True,
            "manual_pts": manual,
            "manual_date": manual_date,
            "history_pts": None if hist_ticks is None else hist_ticks / 4.0,
            "history_days": hist_days,
            "lookback_pts": None if eff_ticks is None else eff_ticks / 4.0,
            "overridden_by_history": bool(manual is not None and hist_ticks is not None),
            "tp1_ticks": tp1,
            "tp1_pts": None if tp1 is None else tp1 / 4.0,
            "source": source,
            "warm": eff_ticks is not None,
            "atr_timeframe": "15m RTH ATR(14)",
            "atr_mult": ATR_MULT,
            "atr_lookback_days": ATR_LOOKBACK_DAYS,
            "status": None,
        }

    async def update_runner_tp(self, price: float) -> dict:
        """Move the runner take-profit (engine + resting limit order)."""
        if not self.engine:
            return {"success": False, "error": "No engine"}
        # Snap to MNQ tick (0.25)
        price = round(float(price) * 4.0) / 4.0
        ok = self.engine.set_runner_target(price_to_ticks(price))
        if not ok:
            return {"success": False, "error": "Runner target not adjustable"}

        broker = None
        opp_id = self.working_exits.get("opp")
        if (
            self.mode == "live"
            and self.topstep
            and opp_id
            and TOPSTEP_ENABLE_ORDERS
        ):
            broker = await self.topstep.modify_order(opp_id, limit_price=price)
            if self.diag:
                self.diag.info(
                    "runner_modify",
                    orderId=opp_id,
                    limitPrice=price,
                    success=broker.get("success"),
                    errorCode=broker.get("errorCode"),
                )

        status = self._engine_status_with_broker()
        await self.broadcast({
            "type": "runner_update",
            "price": price,
            "status": status,
            "broker": broker,
        })
        return {
            "success": True,
            "price": price,
            "status": status,
            "broker": broker,
        }

    def _set_topstep_session(
        self, state: str, message: str = None, reason: str = None
    ):
        self.topstep_session = {
            "state": state,
            "message": message,
            "reason": reason,
            "updated_at": datetime.now(EASTERN).isoformat(),
        }

    async def _broadcast_session(
        self, state: str, message: str, reason: str = None
    ):
        self._set_topstep_session(state, message=message, reason=reason)
        await self.broadcast({
            "type": "session",
            "state": state,
            "message": message,
            "reason": reason,
            "status": self._engine_status_with_broker(),
        })
        if self.diag:
            self.diag.info(
                "topstep_session",
                state=state,
                message=message,
                reason=reason,
            )

    def _looks_like_auth_failure(self, err) -> bool:
        if isinstance(err, TopstepAuthError):
            return True
        text = str(err).lower()
        needles = (
            "401",
            "403",
            "unauthor",
            "not authenticated",
            "invalid token",
            "jwt",
            "expired",
            "login",
            "session",
        )
        return any(n in text for n in needles)

    async def _restart_market_hub(self):
        """Stop/start the SignalR market hub with the current token."""
        if not (
            self.running
            and self.topstep
            and self.contract_id
            and self._live_queue is not None
        ):
            return
        loop = asyncio.get_running_loop()
        if self.market_hub:
            try:
                await asyncio.to_thread(self.market_hub.stop)
            except Exception:
                pass
            self.market_hub = None

        self.market_hub = TopstepMarketHub(
            token_factory=lambda: self.topstep.token,
            contract_id=self.contract_id,
            event_queue=self._live_queue,
            loop=loop,
            hub_url=TOPSTEP_RTC_URL,
        )
        await asyncio.to_thread(self.market_hub.start)

    async def reclaim_topstep_session(self, reason: str) -> bool:
        """Re-login via loginKey and restart the market hub."""
        if self.mode != "live" or not self.topstep:
            return False
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._reclaiming_session:
            return False
        if now - self._last_reclaim_attempt < SESSION_RECLAIM_COOLDOWN_SEC:
            return False

        self._reclaiming_session = True
        self._last_reclaim_attempt = now
        try:
            await self._broadcast_session(
                "lost",
                "Topstep session lost — reclaiming…",
                reason=reason,
            )
            await self._broadcast_session(
                "reclaiming",
                "Re-logging into Topstep…",
                reason=reason,
            )

            ok = await self.topstep.authenticate()
            if not ok:
                await self._broadcast_session(
                    "lost",
                    "Topstep re-login failed — check credentials / try again",
                    reason=reason,
                )
                return False

            await self._restart_market_hub()
            self._last_session_health = loop.time()
            await self._broadcast_session(
                "ok",
                "Topstep session reclaimed",
                reason=reason,
            )
            return True
        except Exception as e:
            await self._broadcast_session(
                "lost",
                f"Topstep reclaim failed: {e}",
                reason=reason,
            )
            return False
        finally:
            self._reclaiming_session = False

    async def handle_hub_lost(self, reason: str):
        """Market hub dropped — restart if auth ok, else full reclaim."""
        if self.mode != "live" or not self.topstep or self._reclaiming_session:
            return
        healthy = await self.topstep.session_healthy()
        self._last_session_health = asyncio.get_running_loop().time()
        if healthy:
            try:
                await self._restart_market_hub()
                await self.broadcast({
                    "type": "status",
                    "message": f"Market hub restarted ({reason})",
                })
                self._set_topstep_session("ok", message="Topstep session ok")
            except Exception as e:
                await self.reclaim_topstep_session(
                    reason=f"hub_restart_failed:{e}"
                )
            return
        await self.reclaim_topstep_session(reason=reason)

    async def ensure_topstep_session(self, reason: str = "health") -> bool:
        """Probe auth health; reclaim automatically if session was stolen."""
        if self.mode != "live" or not self.topstep:
            return True
        if self._reclaiming_session:
            return False

        healthy = await self.topstep.session_healthy()
        self._last_session_health = asyncio.get_running_loop().time()
        if healthy:
            if self.topstep_session.get("state") != "ok":
                self._set_topstep_session("ok", message="Topstep session ok")
            return True

        return await self.reclaim_topstep_session(reason=reason)

    async def sync_broker_position(self, reason: str = "manual") -> dict:
        """Reconcile local engine state against Topstep open positions.

        Detects external flattens / partial closes (e.g. Topstep auto TP) and
        books them on the engine without sending more broker orders.
        """
        client = await self.ensure_topstep()
        positions = await client.search_open_positions()
        contract_id = self.contract_id
        match = None
        if contract_id:
            match = next(
                (p for p in positions if p.get("contractId") == contract_id),
                None,
            )
        elif positions:
            match = positions[0]
            contract_id = match.get("contractId")

        signed = _broker_signed_size(match)
        abs_size = abs(signed)
        ts = datetime.now(EASTERN)
        mark = None
        if self.engine:
            mark = (
                self.engine.mark_price
                if self.engine.mark_price is not None
                else self.engine.prev_price
            )
        if mark is None and match and match.get("averagePrice") is not None:
            mark = price_to_ticks(float(match["averagePrice"]))
        if mark is None:
            mark = 0

        note = "ok"
        desync = False
        reconciled: list[dict] = []
        engine_legs = self.engine.open_leg_count() if self.engine else 0
        engine_dir = (
            self.engine.position.direction
            if self.engine and self.engine.position
            else 0
        )
        engine_signed = engine_dir * engine_legs

        if self.engine and engine_legs > 0 and abs_size == 0:
            # Broker already flat — something else closed us out
            reconciled = self.engine._close_all("external_flat", mark, ts)
            note = "engine_flattened_external"
            desync = True
            # Drop any resting TP/stop orders left behind
            try:
                await self.cancel_working_and_open_orders(
                    reason="external_flat"
                )
            except Exception:
                pass
        elif self.engine and engine_legs > 0 and abs_size > 0:
            same_side = (engine_signed > 0 and signed > 0) or (
                engine_signed < 0 and signed < 0
            )
            if not same_side:
                note = "broker_opposite_side"
                desync = True
            elif abs_size < engine_legs:
                trimmed = engine_legs - abs_size
                reconciled = self.engine._close_n_legs(
                    trimmed, "external_partial", mark, ts
                )
                note = "engine_trimmed_to_broker"
                desync = True
                # Likely TP1 fill at broker — resize stop to remaining size
                if abs_size > 0 and abs_size <= max(1, LOTS - TP1_LOTS):
                    await self.on_single_leg_filled_broker("tp1")
            elif abs_size > engine_legs:
                note = "broker_larger_than_engine"
                desync = True
        elif self.engine and engine_legs == 0 and abs_size > 0:
            note = "broker_open_engine_flat"
            desync = True

        self.broker_snapshot = {
            "size": abs_size,
            "signed_size": signed,
            "average_price": (
                float(match["averagePrice"])
                if match and match.get("averagePrice") is not None
                else None
            ),
            "contract_id": contract_id,
            "synced_at": ts.isoformat(),
            "desync": desync,
            "note": note,
            "reason": reason,
        }
        self._last_broker_sync = asyncio.get_running_loop().time()
        await self.refresh_combine_basis()
        await self.refresh_topstep_day_pnl()

        if self.diag:
            self.diag.info(
                "broker_sync",
                reason=reason,
                broker_size=abs_size,
                broker_signed=signed,
                engine_legs=self.engine.open_leg_count() if self.engine else 0,
                note=note,
                desync=desync,
            )

        # Broadcast local exits / trade summaries without placing new orders
        for action in reconciled:
            await self.broadcast({"type": "action", "data": action})

        status = self._engine_status_with_broker()
        notify = reason != "poll" or desync or bool(reconciled)
        if status and notify:
            await self.broadcast({
                "type": "sync_result",
                "status": status,
                "reconciled": len(reconciled),
                "message": (
                    f"Broker sync: {note.replace('_', ' ')}"
                    f" · broker {signed:+d} · engine legs "
                    f"{self.engine.open_leg_count() if self.engine else 0}"
                ),
            })

        return {
            "success": True,
            "broker": dict(self.broker_snapshot),
            "reconciled_actions": len(reconciled),
            "status": status,
            "positions": positions,
        }

    async def close_all_positions(self, price: Optional[int] = None) -> dict:
        """Flatten broker positions (live) and/or local engine position."""
        result = {
            "engine": None,
            "broker": None,
        }

        if (
            self.engine
            and self.engine.position
            and self.engine.position.direction != 0
        ):
            fill_price = (
                price
                if price is not None
                else (
                    self.engine.mark_price
                    or self.engine.prev_price
                    or self.engine.position.entry_price
                )
            )
            ts = datetime.now(EASTERN)
            actions = self.engine._close_all("manual_close", fill_price, ts)
            for action in actions:
                await self.broadcast({"type": "action", "data": action})
            result["engine"] = {
                "success": True,
                "actions": actions,
                "status": self._engine_status_with_broker(),
            }
            await self.broadcast({
                "type": "tick",
                "price": fill_price / 4.0,
                "timestamp": ts.isoformat(),
                "status": self._engine_status_with_broker(),
            })

        # Broker flatten only in live mode (replay/test stay local-engine only)
        if self.mode == "live" and TOPSTEP_USERNAME and TOPSTEP_API_KEY:
            try:
                client = await self.ensure_topstep()
                result["broker"] = await client.close_all_positions()
                self._clear_working_exits()
            except Exception as e:
                result["broker"] = {"success": False, "error": str(e)}

        if result["engine"] is None and result["broker"] is None:
            return {"success": True, "message": "No open positions"}

        broker_ok = (
            result["broker"] is None
            or result["broker"].get("success", False)
            or (
                not result["broker"].get("closedPositions")
                and not result["broker"].get("error")
            )
        )
        engine_ok = result["engine"] is None or result["engine"].get(
            "success", False
        )
        result["success"] = broker_ok and engine_ok
        if result.get("engine") and self.engine:
            result["engine"]["status"] = self._engine_status_with_broker()
        return result

    async def _market_data_loop(
        self,
        mode: str,
        session_date: Optional[str] = None,
        speed: Union[str, float] = 50,
    ):
        """Main loop for processing market data."""
        try:
            if mode == "test":
                await self._simulated_data_loop()
            elif mode == "replay":
                await self._replay_data_loop(session_date, speed)
            else:
                await self._live_data_loop()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.broadcast({
                "type": "status",
                "message": f"Data loop failed: {e}",
            })
            self.running = False

    async def _simulated_data_loop(self):
        """Simulated market data for testing."""
        import random

        base_price = 85000  # ~21250.00 in MNQ points (ticks * 0.25)
        self.engine.update_profile(
            poc=base_price,
            vah=base_price + 160,  # >= MIN_POC_DIST (120)
            val=base_price - 160,
            ts=datetime.now(EASTERN),
        )

        price = base_price
        while self.running:
            price += random.randint(-2, 2)

            ts = datetime.now(EASTERN)
            is_rth = RTH_START <= ts.time() < RTH_END

            actions = self.engine.on_tick(price, ts, is_rth)

            for action in actions:
                await self.broadcast({
                    "type": "action",
                    "data": action,
                })

            await self.broadcast({
                "type": "tick",
                "price": price / 4.0,
                "timestamp": ts.isoformat(),
                "status": self.engine.get_status(),
            })

            await asyncio.sleep(0.1)

    async def _replay_data_loop(
        self,
        session_date: str,
        speed: Union[str, float] = 50,
    ):
        """Replay a historical RTH session from output/sessions/*.npy."""
        path = resolve_session_file(session_date, instrument=INSTRUMENT)
        data = await asyncio.to_thread(np.load, path)

        prices = np.ascontiguousarray(data["last"], dtype=np.int32)
        stamps = np.ascontiguousarray(data["ts_100ns"], dtype=np.int64)
        sizes = np.ascontiguousarray(data["volume"], dtype=np.int64)
        count = len(prices)
        if count == 0:
            raise RuntimeError(f"Session {session_date} is empty")

        await self.broadcast({
            "type": "status",
            "message": (
                f"Building value-area profile for {session_date} "
                f"({count:,} ticks)…"
            ),
        })

        base, size = price_window(int(prices.min()), int(prices.max()))

        def _build_profile():
            return sweep_rth_profile(
                prices, sizes, stamps, base=base, size=size
            )

        poc_arr, vah_arr, val_arr = await asyncio.to_thread(_build_profile)

        speed_key = (
            str(speed).lower()
            if not isinstance(speed, (int, float))
            else None
        )
        if speed_key in REPLAY_SPEEDS:
            speed_factor = REPLAY_SPEEDS[speed_key]
        else:
            try:
                speed_factor = float(speed)
            except (TypeError, ValueError):
                speed_factor = 50.0
            if speed_factor <= 0:
                speed_factor = None  # treat as max

        await self.broadcast({
            "type": "status",
            "message": (
                f"Replaying {session_date} at "
                f"{'max' if speed_factor is None else f'{speed_factor:g}x'} "
                f"speed"
            ),
        })

        loop = asyncio.get_running_loop()
        last_progress_pct = -1
        last_ui_broadcast = 0.0
        ui_interval = 0.05  # ~20 chart updates/sec max
        NS_PER_SEC = 10_000_000

        shadow_replay = {
            "id": uuid.uuid4().hex,
            "path": str(Path(path).resolve()),
            "date": session_date,
            "instrument": INSTRUMENT,
            "index": 0,
        }
        self.shadow_replay = shadow_replay

        for i in range(count):
            if not self.running:
                break

            price = int(prices[i])
            ts = from_100ns(int(stamps[i])).astimezone(EASTERN)
            t = ts.time()
            is_rth = RTH_START <= t < RTH_END

            self.engine.update_profile(
                poc=int(poc_arr[i]),
                vah=int(vah_arr[i]),
                val=int(val_arr[i]),
                ts=ts,
            )
            # Cap absurd volumes from legacy mis-mapped npz fields
            raw_sz = int(sizes[i]) if i < len(sizes) else 1
            vol = 1 if raw_sz <= 0 or raw_sz > 500 else raw_sz
            actions = self.engine.on_tick(price, ts, is_rth, volume=vol)
            shadow_replay["index"] = i + 1

            for action in actions:
                await self.broadcast({"type": "action", "data": action})

            now = loop.time()
            should_push_tick = (
                actions
                or i == 0
                or i == count - 1
                or (now - last_ui_broadcast) >= ui_interval
            )
            if should_push_tick:
                await self.broadcast({
                    "type": "tick",
                    "price": price / 4.0,
                    "timestamp": ts.isoformat(),
                    "status": self.engine.get_status(),
                })
                last_ui_broadcast = now

            pct = int((i + 1) * 100 / count)
            if pct > last_progress_pct:
                await self.broadcast({
                    "type": "replay_progress",
                    "session_date": session_date,
                    "index": i + 1,
                    "total": count,
                    "pct": pct,
                    "timestamp": ts.isoformat(),
                })
                last_progress_pct = pct

            # Pace relative to recorded timestamps
            if speed_factor is not None and i + 1 < count:
                delta_ns = int(stamps[i + 1]) - int(stamps[i])
                if delta_ns > 0:
                    sleep_s = (delta_ns / NS_PER_SEC) / speed_factor
                    # Cap pathological gaps (halts) so replay doesn't stall
                    sleep_s = min(sleep_s, 0.5)
                    if sleep_s > 0.0005:
                        await asyncio.sleep(sleep_s)
                    elif i % 500 == 0:
                        await asyncio.sleep(0)
                elif i % 500 == 0:
                    await asyncio.sleep(0)
            elif i % 2000 == 0:
                await asyncio.sleep(0)

        if self.running:
            await self.broadcast({
                "type": "replay_progress",
                "session_date": session_date,
                "index": count,
                "total": count,
                "pct": 100,
                "done": True,
            })
            await self.broadcast({
                "type": "status",
                "message": f"Replay finished for {session_date}",
            })
        self.running = False

    async def _broker_position_for_contract(self) -> Optional[dict]:
        if not self.topstep or not self.contract_id:
            return None
        positions = await self.topstep.search_open_positions()
        return next(
            (p for p in positions if p.get("contractId") == self.contract_id),
            None,
        )

    async def _broker_signed_for_contract(self) -> int:
        return _broker_signed_size(await self._broker_position_for_contract())

    async def _execute_live_actions(self, actions: list[dict]):
        """Broadcast engine actions and optionally place broker orders."""
        for action in actions:
            await self.broadcast({"type": "action", "data": action})

        if (
            self.mode != "live"
            or not self.topstep
            or not self.contract_id
            or not actions
        ):
            return

        enters = [a for a in actions if a.get("action") == "enter"]
        pyramids = [a for a in actions if a.get("action") == "pyramid_add"]
        stop_updates = [a for a in actions if a.get("action") == "update_stop"]
        exits = [a for a in actions if a.get("action") == "exit"]
        fully_flat = any(a.get("action") == "trade_summary" for a in actions)

        try:
            for action in enters:
                # Clear any leftover working orders before a new entry
                await self.cancel_working_and_open_orders(reason="pre_enter")
                result = await self.topstep.execute_strategy_action(
                    action,
                    contract_id=self.contract_id,
                    enable_orders=TOPSTEP_ENABLE_ORDERS,
                )
                if result:
                    await self.broadcast({"type": "broker", "data": result})
                    if self.diag:
                        self.diag.info("broker", **_flatten_broker_log(result))
                    broker = result.get("broker") or {}
                    if broker.get("success") is False:
                        # Roll back engine position so we don't log a fake trade
                        if self.engine:
                            self.engine.abort_unfilled_entry(
                                ts=datetime.now(EASTERN)
                            )
                        await self.broadcast({
                            "type": "status",
                            "message": (
                                "Broker entry rejected — rolled back local "
                                "position"
                            ),
                        })
                    elif not result.get("skipped"):
                        try:
                            await self.place_live_exit_brackets(action)
                        except Exception as bracket_err:
                            if self.diag:
                                self.diag.info(
                                    "exit_brackets_error",
                                    error=str(bracket_err),
                                )
                            await self.broadcast({
                                "type": "status",
                                "message": (
                                    f"Exit brackets failed: {bracket_err}"
                                ),
                            })

            for action in pyramids:
                result = await self.topstep.execute_strategy_action(
                    action,
                    contract_id=self.contract_id,
                    enable_orders=TOPSTEP_ENABLE_ORDERS,
                )
                if result:
                    await self.broadcast({"type": "broker", "data": result})
                    if self.diag:
                        self.diag.info("broker", **_flatten_broker_log(result))
                    broker = result.get("broker") or {}
                    if broker.get("success") is False:
                        if self.engine:
                            self.engine.abort_pyramid_add(ts=datetime.now(EASTERN))
                        await self.broadcast({
                            "type": "status",
                            "message": "Broker pyramid add rejected — kept base unit",
                        })
                    elif not result.get("skipped"):
                        new_stop = int(action.get("new_stop") or 0)
                        tot_qty = int(action.get("total_qty") or 0)
                        if new_stop > 0 and tot_qty > 0:
                            await self.update_live_stop_order(
                                new_stop, size=tot_qty, reason="pyramid_add"
                            )

            for action in stop_updates:
                new_stop = int(action.get("price") or 0)
                if new_stop > 0:
                    await self.update_live_stop_order(
                        new_stop,
                        reason=str(action.get("reason") or "trail"),
                    )

            if exits:
                flatten = any(
                    a.get("reason") in (
                        "session_close",
                        "manual_close",
                        "external_flat",
                        "daily_profit_cap",
                    )
                    for a in exits
                )
                stop_exit = any(a.get("reason") == "stop" for a in exits)

                if flatten or stop_exit or fully_flat:
                    # Done with the trade (or stopping out) — cancel exits
                    await self.cancel_working_and_open_orders(
                        reason="exit_flatten"
                    )
                    signed = await self._broker_signed_for_contract()
                    if signed != 0:
                        result = await self.topstep.execute_strategy_action(
                            {"action": "exit", "reason": "session_close"},
                            contract_id=self.contract_id,
                            enable_orders=TOPSTEP_ENABLE_ORDERS,
                        )
                        if result:
                            await self.broadcast({
                                "type": "broker",
                                "data": result,
                            })
                            if self.diag:
                                self.diag.info(
                                    "broker", **_flatten_broker_log(result)
                                )
                    await self.cancel_working_and_open_orders(
                        reason="post_flatten"
                    )
                else:
                    # Single leg target exit (TP1 or runner closed first)
                    for action in exits:
                        leg_key = (
                            "opp"
                            if action.get("kind") == "opp"
                            or action.get("leg") == 1
                            else "tp1"
                        )
                        order_id = self.working_exits.get(leg_key)
                        if order_id and TOPSTEP_ENABLE_ORDERS:
                            try:
                                await self.topstep.cancel_order(order_id)
                            except Exception:
                                pass
                            self.working_exits[leg_key] = None

                        signed = await self._broker_signed_for_contract()
                        # Engine already dropped this leg. Only market out
                        # contracts the resting limit has not taken yet.
                        engine_open = (
                            self.engine.open_leg_count() if self.engine else 0
                        )
                        extra = abs(signed) - engine_open
                        if extra > 0:
                            close_action = dict(action)
                            close_action["quantity"] = extra
                            result = await self.topstep.execute_strategy_action(
                                close_action,
                                contract_id=self.contract_id,
                                enable_orders=TOPSTEP_ENABLE_ORDERS,
                            )
                            if result:
                                await self.broadcast({
                                    "type": "broker",
                                    "data": result,
                                })
                                if self.diag:
                                    self.diag.info(
                                        "broker",
                                        **_flatten_broker_log(result),
                                    )
                                broker = result.get("broker") or {}
                                if broker.get("success") is False:
                                    await self.sync_broker_position(
                                        reason="after_failed_exit"
                                    )
                        elif self.diag:
                            self.diag.info(
                                "exit_already_filled",
                                leg=leg_key,
                                broker_size=abs(signed),
                                engine_open=engine_open,
                            )
                        await self.on_single_leg_filled_broker(leg_key)

                if fully_flat:
                    await self.cancel_working_and_open_orders(
                        reason="trade_done"
                    )

        except Exception as e:
            if self.diag:
                self.diag.info("broker_error", error=str(e))
            await self.broadcast({
                "type": "status",
                "message": f"Broker action error: {e}",
            })
            if self._looks_like_auth_failure(e):
                await self.reclaim_topstep_session(reason=f"broker_action:{e}")
            else:
                try:
                    await self.sync_broker_position(reason="after_broker_error")
                except Exception:
                    pass

    async def _broadcast_live_tick(
        self, price: float, ts: datetime, force: bool = False
    ):
        if not self.engine:
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        last = getattr(self, "_last_live_tick_broadcast", 0.0)
        if not force and (now - last) < 0.1:
            return
        self._last_live_tick_broadcast = now
        try:
            await self.broadcast({
                "type": "tick",
                "price": price,
                "timestamp": ts.isoformat(),
                "status": self._engine_status_with_broker(),
            })
        finally:
            self._last_live_tick_broadcast = loop.time()

    def _append_live_tick(self, trade) -> None:
        """Persist print for VA rebuild / backtests (best-effort)."""
        if not self.tick_store:
            return
        try:
            self.tick_store.append(
                ts_100ns=timestamp_100ns(trade.timestamp),
                price_ticks=int(trade.price_ticks),
                volume=max(1, int(trade.volume)),
                ts=trade.timestamp,
            )
            self._live_ticks_saved += 1
            self._live_last_tick_at = trade.timestamp.isoformat()
            now_mono = monotonic_time.monotonic()
            if now_mono - self._last_live_tick_flush >= BG_COLLECTOR_FLUSH_SEC:
                self.tick_store.flush()
                self._last_live_tick_flush = now_mono
        except OSError as exc:
            if self.diag:
                self.diag.info("tick_store_append_failed", error=str(exc))

    async def _fetch_history_bars(
        self,
        contract_id: str,
        start: datetime,
        end: datetime,
    ) -> list[dict]:
        """Pull 1s bars (1m fallback) for [start, end)."""
        if end <= start:
            return []
        chunk = timedelta(seconds=15_000)
        cursor = start
        all_bars: list[dict] = []
        while cursor < end and self.running:
            chunk_end = min(cursor + chunk, end)
            try:
                bars = await self.topstep.retrieve_bars(
                    contract_id=contract_id,
                    start_time=cursor.astimezone(timezone.utc),
                    end_time=chunk_end.astimezone(timezone.utc),
                    unit=1,
                    unit_number=1,
                    limit=20000,
                    live=TOPSTEP_CONTRACT_LIVE,
                    include_partial_bar=True,
                )
            except Exception as e:
                await self.broadcast({
                    "type": "status",
                    "message": (
                        f"1s history failed ({e}); retrying with 1-minute "
                        "bars…"
                    ),
                })
                bars = await self.topstep.retrieve_bars(
                    contract_id=contract_id,
                    start_time=start.astimezone(timezone.utc),
                    end_time=end.astimezone(timezone.utc),
                    unit=2,
                    unit_number=1,
                    limit=20000,
                    live=TOPSTEP_CONTRACT_LIVE,
                    include_partial_bar=True,
                )
                return bars
            all_bars.extend(bars)
            cursor = chunk_end
        return all_bars

    async def _process_live_trade(self, payload: dict):
        trade = trade_from_payload(payload)
        if not trade or not self.engine:
            return

        # Save every print, including outside RTH, for later backtests.
        # The developing value area is cash-session only (09:30–16:00 ET).
        t = trade.timestamp.astimezone(EASTERN).time()
        is_rth = RTH_START <= t < RTH_END
        self._append_live_tick(trade)

        # Ignore strategy/VA updates until history seeding finishes
        if not self.engine.entries_enabled and not getattr(
            self, "_live_seed_done", False
        ):
            return

        if is_rth:
            self.value_area.maybe_roll_day(trade.timestamp)
            profile = self.value_area.add(trade.price_ticks, trade.volume)
            if profile:
                poc, vah, val = profile
                self.engine.update_profile(
                    poc=poc, vah=vah, val=val, ts=trade.timestamp
                )

        actions = self.engine.on_tick(
            trade.price_ticks,
            trade.timestamp,
            is_rth,
            volume=max(1, int(trade.volume)),
        )
        await self._execute_live_actions(actions)
        await self._broadcast_live_tick(
            trade.raw_price, trade.timestamp, force=bool(actions)
        )

    async def _seed_atr_5m_tracker(
        self,
        tracker: RollingFiveMinAtrTracker,
        client: Optional[TopstepClient],
        contract_id: Optional[str],
        now: Optional[datetime] = None,
    ) -> int:
        """Best-effort seed of rolling past-hour 5m ATR from Topstep 5m bars."""
        if not client or not contract_id or not hasattr(client, "retrieve_bars"):
            return 0
        ref = now or datetime.now(EASTERN)
        start = ref - timedelta(minutes=70)
        try:
            bars = await client.retrieve_bars(
                contract_id=contract_id,
                start_time=start.astimezone(timezone.utc),
                end_time=ref.astimezone(timezone.utc),
                unit=2,
                unit_number=5,
                limit=20,
                live=TOPSTEP_CONTRACT_LIVE,
                include_partial_bar=True,
            )
        except Exception as exc:
            logger.debug("5m ATR bar seed failed: %s", exc)
            return 0
        if not bars:
            return 0
        return await asyncio.to_thread(seed_atr_5m_from_bars, tracker, bars)

    def current_atr_5m_snapshot(self) -> dict:
        """Current rolling past-hour 5m ATR snapshot for UI and API."""
        if self.running and self.engine is not None:
            if self.mode == "live":
                return self.engine.atr_5m.snapshot(now=datetime.now(EASTERN))
            return self.engine.atr_5m.snapshot()
        if self._bg_atr_5m_instrument != INSTRUMENT:
            self.bg_atr_5m.reset()
            self._bg_atr_5m_instrument = INSTRUMENT
        return self.bg_atr_5m.snapshot(now=datetime.now(EASTERN))

    async def _seed_live_value_area(self, contract_id: str) -> dict:
        """Rebuild today's RTH VA: prefer stored live ticks; bars only for gaps."""
        now = datetime.now(EASTERN)
        day = now.date()
        day_s = day.isoformat()
        rth_open = datetime.combine(day, RTH_START, tzinfo=EASTERN)
        rth_end = datetime.combine(day, RTH_END, tzinfo=EASTERN)
        end = min(now, rth_end)

        # Seed informational past-hour 5m ATR even pre-RTH or early in RTH.
        atr_5m_bars_seeded = 0
        if self.engine is not None:
            atr_5m_bars_seeded = await self._seed_atr_5m_tracker(
                self.engine.atr_5m, self.topstep, contract_id, now=now
            )

        if now < rth_open:
            return {
                "seeded": False,
                "reason": "before_rth",
                "bars": 0,
                "ticks": 0,
                "message": (
                    "Before 09:30 ET — value area starts at the open "
                    "from live RTH trades"
                ),
            }

        open_100ns = timestamp_100ns(rth_open)
        end_100ns = timestamp_100ns(end)
        ts_arr, px_arr, vol_arr = load_ticks(
            INSTRUMENT,
            day_s,
            start_100ns=open_100ns,
            end_100ns=end_100ns,
        )

        await self.broadcast({
            "type": "status",
            "message": (
                f"Seeding value area {rth_open.strftime('%H:%M')}→"
                f"{end.strftime('%H:%M')} ET "
                f"({len(ts_arr):,} stored RTH ticks)…"
            ),
        })

        bars_used = 0
        ticks_used = 0
        profile = None
        last_close = None
        bar_end = end
        fallback_atr_5m = (
            self.engine.atr_5m
            if self.engine is not None and atr_5m_bars_seeded == 0
            else None
        )

        # Gap before first stored tick → Topstep bars only for that window
        if len(ts_arr) > 0:
            first_ts = from_100ns(int(ts_arr[0])).astimezone(EASTERN)
            if first_ts > rth_open + timedelta(seconds=2):
                bar_end = first_ts
                await self.broadcast({
                    "type": "status",
                    "message": (
                        f"Filling VA gap with bars until first stored tick "
                        f"@ {first_ts.strftime('%H:%M:%S')} ET…"
                    ),
                })
                all_bars = await self._fetch_history_bars(
                    contract_id, rth_open, bar_end
                )
                profile, last_close, bars_used = await asyncio.to_thread(
                    seed_value_area_from_bars,
                    self.value_area,
                    all_bars,
                    end_before=first_ts,  # py3.9+: to_thread passes kwargs
                    vwap=self.engine.vwap,
                    tpo=self.engine.tpo,
                    atr_5m=fallback_atr_5m,
                )
            # Prefer exact ticks for the covered range
            profile2, last2, ticks_used = await asyncio.to_thread(
                seed_value_area_from_ticks,
                self.value_area,
                ts_arr,
                px_arr,
                vol_arr,
                vwap=self.engine.vwap,
                tpo=self.engine.tpo,
                atr_5m=fallback_atr_5m,
            )
            if profile2:
                profile = profile2
            if last2 is not None:
                last_close = last2
        else:
            all_bars = await self._fetch_history_bars(
                contract_id, rth_open, end
            )
            profile, last_close, bars_used = await asyncio.to_thread(
                seed_value_area_from_bars,
                self.value_area,
                all_bars,
                vwap=self.engine.vwap,
                tpo=self.engine.tpo,
                atr_5m=fallback_atr_5m,
            )

        ts = end
        if profile:
            poc, vah, val = profile
            self.engine.update_profile(poc=poc, vah=vah, val=val, ts=ts)
            if last_close is not None:
                px = price_to_ticks(last_close)
                self.engine.prev_price = px
                self.engine.mark_price = px
                ref_poc = (
                    self.engine.tpo.poc
                    if self.engine.strategy_mode == "xfa_breakout" and self.engine.tpo.poc > 0
                    else poc
                )
                if px > ref_poc:
                    self.engine.origin = 1
                elif px < ref_poc:
                    self.engine.origin = -1
                else:
                    self.engine.origin = 0
                if self.engine.strategy_mode == "combine_vwap":
                    hi_b, lo_b = self.engine.vwap.band_ticks(1.5)
                    self.engine._was_inside_vwap = bool(hi_b > 0 and lo_b > 0 and lo_b < px < hi_b)
            await self._broadcast_live_tick(
                last_close or ticks_to_price(poc), ts, force=True
            )

        # Bind the engine to today's session so the first live on_tick does not
        # treat None→today as a day roll and wipe seeded VWAP / 30m TPO.
        if self.engine is not None:
            self.engine.session_date = day_s

        parts = []
        if ticks_used:
            parts.append(f"{ticks_used:,} stored ticks")
        if bars_used:
            parts.append(f"{bars_used:,} history bars")
        msg = (
            "VA seeded from " + " + ".join(parts)
            if parts
            else "No ticks/bars — VA will build from live trades"
        )
        return {
            "seeded": ticks_used > 0 or bars_used > 0,
            "bars": bars_used,
            "ticks": ticks_used,
            "profile": {
                "poc": self.engine.profile.poc / 4.0,
                "vah": self.engine.profile.vah / 4.0,
                "val": self.engine.profile.val / 4.0,
            }
            if self.engine.profile.poc
            else None,
            "message": msg,
        }

    async def _process_live_quote(self, payload: dict):
        """UI mark from quotes only — strategy is driven by trades."""
        if not self.engine:
            return
        bid = payload.get("bestBid")
        ask = payload.get("bestAsk")
        if bid is not None and ask is not None:
            self.engine.set_bbo(
                price_to_ticks(float(bid)),
                price_to_ticks(float(ask)),
            )
        last = payload.get("lastPrice")
        if last is None:
            if bid is None or ask is None:
                return
            last = (float(bid) + float(ask)) / 2.0

        ts = datetime.now(EASTERN)
        raw = payload.get("timestamp")
        if raw:
            try:
                ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=EASTERN)
            except ValueError:
                pass

        # Refresh mark_price only; keep prev_price strictly for trade prints
        self.engine.mark_price = price_to_ticks(float(last))
        await self._broadcast_live_tick(float(last), ts)

    async def _live_data_loop(self):
        """Live TopstepX quotes/trades via SignalR + REST order routing."""
        if not self.topstep:
            raise RuntimeError("Topstep client not authenticated")

        contract = await self.topstep.resolve_contract(
            contract_id=TOPSTEP_CONTRACT_ID or None,
            search_text=TOPSTEP_SYMBOL_SEARCH,
            live=TOPSTEP_CONTRACT_LIVE,
        )
        self.contract_id = contract["id"]
        self.value_area = DevelopingValueArea()
        self._live_queue = asyncio.Queue(maxsize=5000)
        self._live_seed_done = False
        self.engine.entries_enabled = False
        if self.tick_store:
            self.tick_store.close()
        self.tick_store = LiveTickStore(INSTRUMENT)
        await self._broadcast_bg_collector_status()

        _log_order_routing_mode("live_start")
        await self.broadcast({
            "type": "status",
            "message": (
                f"Live mode on {contract.get('name')} ({self.contract_id}) "
                f"account={self.topstep.account_id} "
                f"orders={'ON' if TOPSTEP_ENABLE_ORDERS else 'OFF'}"
            ),
        })
        if self.diag:
            self.diag.info(
                "live_contract",
                name=contract.get("name"),
                contract=self.contract_id,
                account=self.topstep.account_id,
                orders=TOPSTEP_ENABLE_ORDERS,
            )

        # Rebuild today's VA before connecting trade stream / allowing entries
        try:
            seed = await self._seed_live_value_area(self.contract_id)
            await self.broadcast({
                "type": "status",
                "message": seed.get("message") or "VA seed finished",
            })
            if self.diag:
                self.diag.info(
                    "va_seed",
                    seeded=seed.get("seeded"),
                    bars=seed.get("bars"),
                    ticks=seed.get("ticks"),
                    reason=seed.get("reason"),
                    poc=(seed.get("profile") or {}).get("poc"),
                    vah=(seed.get("profile") or {}).get("vah"),
                    val=(seed.get("profile") or {}).get("val"),
                    message=seed.get("message"),
                )
            if seed.get("profile"):
                await self.broadcast({
                    "type": "status",
                    "message": (
                        f"Seeded POC {seed['profile']['poc']:.2f} · "
                        f"VAH {seed['profile']['vah']:.2f} · "
                        f"VAL {seed['profile']['val']:.2f}"
                    ),
                })
        except Exception as e:
            if self.diag:
                self.diag.info("va_seed_failed", error=str(e))
            await self.broadcast({
                "type": "status",
                "message": (
                    f"VA seed failed ({e}); continuing with live-only profile"
                ),
            })

        self._live_seed_done = True
        self.engine.entries_enabled = True
        await self.refresh_topstep_day_pnl()
        if self.diag:
            self.diag.info(
                "entries_enabled",
                contract=self.contract_id,
                account=self.topstep.account_id if self.topstep else None,
                orders=TOPSTEP_ENABLE_ORDERS,
            )
        await self.broadcast({
            "type": "status",
            "message": "VA ready — entries enabled",
        })

        loop = asyncio.get_running_loop()
        self.market_hub = TopstepMarketHub(
            token_factory=lambda: self.topstep.token,
            contract_id=self.contract_id,
            event_queue=self._live_queue,
            loop=loop,
            hub_url=TOPSTEP_RTC_URL,
        )
        await asyncio.to_thread(self.market_hub.start)
        self._last_session_health = loop.time()
        self._last_broker_sync = 0.0
        await self._broadcast_session(
            "ok", "Topstep session ok", reason="live_start"
        )
        try:
            while self.running:
                try:
                    event = await asyncio.wait_for(
                        self._live_queue.get(), timeout=1.0
                    )
                except asyncio.TimeoutError:
                    event = None

                if event:
                    kind = event[0]
                    if kind == "status":
                        await self.broadcast({
                            "type": "status",
                            "message": event[1],
                        })
                    elif kind == "hub_lost":
                        await self.handle_hub_lost(
                            reason=str(
                                event[1] if len(event) > 1 else "hub_lost"
                            )
                        )
                    elif kind == "trade":
                        await self._process_live_trade(event[2])
                    elif kind == "quote":
                        await self._process_live_quote(event[2])

                # Clock-based RTH close guard in case trade feed goes quiet
                now_et = datetime.now(EASTERN)
                is_rth_now = RTH_START <= now_et.time() < RTH_END
                if (
                    not is_rth_now
                    and self.engine
                    and self.engine.session_date
                    and self.engine.store_closed_session(self.engine.session_date)
                ):
                    await self.broadcast({
                        "type": "prior_session",
                        "status": self._engine_status_with_broker(),
                    })
                if (
                    not is_rth_now
                    and self.engine
                    and self.engine.position
                    and self.engine.position.direction != 0
                ):
                    mark = (
                        self.engine.mark_price
                        or self.engine.prev_price
                        or self.engine.position.entry_price
                    )
                    actions = self.engine._close_all(
                        "session_close", mark, now_et
                    )
                    await self._execute_live_actions(actions)
                    await self._broadcast_live_tick(
                        mark / 4.0, now_et, force=True
                    )

                now = loop.time()
                if now - self._last_broker_sync >= BROKER_SYNC_INTERVAL_SEC:
                    try:
                        await self.sync_broker_position(reason="poll")
                    except Exception as e:
                        if self.diag:
                            self.diag.info("broker_sync_error", error=str(e))
                        self._last_broker_sync = now
                        if self._looks_like_auth_failure(e):
                            await self.reclaim_topstep_session(
                                reason=f"broker_sync:{e}"
                            )

                if now - self._last_session_health >= (
                    SESSION_HEALTH_INTERVAL_SEC
                ):
                    await self.ensure_topstep_session(reason="health_poll")
        finally:
            if self.market_hub:
                await asyncio.to_thread(self.market_hub.stop)
                self.market_hub = None
            if self.tick_store:
                try:
                    self.tick_store.flush()
                    self.tick_store.close()
                except OSError:
                    pass
                self.tick_store = None
            self.running = False
            if not self._suppress_bg_resume:
                self._resume_bg_tick_collector()

    def bg_tick_collector_status(self) -> dict:
        """Snapshot of tick recording status across live and background modes."""
        market_open = is_futures_market_open()
        atr_5m = self.current_atr_5m_snapshot()
        if self.running and self.mode == "live":
            collecting = self.tick_store is not None
            return {
                "enabled": ENABLE_BG_TICK_COLLECTOR,
                "state": "live_strategy",
                "collecting": collecting,
                "source": "live_strategy",
                "market_open": market_open,
                "instrument": INSTRUMENT,
                "contract_id": self.contract_id,
                "ticks_saved": self._live_ticks_saved,
                "last_tick_at": self._live_last_tick_at,
                "atr_5m_1h": atr_5m,
                "error": None,
            }
        snap = dict(self._bg_collector_status)
        snap["enabled"] = ENABLE_BG_TICK_COLLECTOR
        snap["source"] = "background"
        snap["market_open"] = market_open
        snap["atr_5m_1h"] = atr_5m
        return snap

    async def _broadcast_bg_collector_status(self) -> None:
        await self.broadcast({
            "type": "tick_collector",
            "data": self.bg_tick_collector_status(),
        })

    async def _set_bg_collector_status(
        self,
        *,
        state: str,
        collecting: bool,
        instrument: Optional[str] = None,
        contract_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        prev_state = self._bg_collector_status.get("state")
        prev_collecting = self._bg_collector_status.get("collecting")
        prev_error = self._bg_collector_status.get("error")
        prev_inst = self._bg_collector_status.get("instrument")
        prev_contract = self._bg_collector_status.get("contract_id")
        self._bg_collector_status.update({
            "state": state,
            "collecting": collecting,
            "instrument": instrument if instrument is not None else INSTRUMENT,
            "contract_id": contract_id,
            "error": error,
        })
        changed = (
            state != prev_state
            or collecting != prev_collecting
            or error != prev_error
            or self._bg_collector_status["instrument"] != prev_inst
            or contract_id != prev_contract
        )
        if changed:
            await self._broadcast_bg_collector_status()

    def _signal_bg_collector_wake(self) -> None:
        if self._bg_collector_wake is not None:
            self._bg_collector_wake.set()
        q = self._bg_queue
        if q is not None:
            try:
                q.put_nowait(("wakeup",))
            except asyncio.QueueFull:
                pass

    def start_bg_tick_collector(self) -> None:
        """Start the always-on background tick collector task."""
        if self._bg_collector_task and not self._bg_collector_task.done():
            return
        self._bg_collector_stop = asyncio.Event()
        self._bg_collector_wake = asyncio.Event()
        self._bg_collector_idle = asyncio.Event()
        self._bg_collector_idle.set()
        self._bg_collector_paused = False
        self._suppress_bg_resume = False
        self._bg_collector_task = asyncio.create_task(
            self._bg_tick_collector_loop()
        )

    async def stop_bg_tick_collector(self) -> None:
        """Stop the background tick collector cleanly on shutdown."""
        if self._bg_collector_stop is not None:
            self._bg_collector_stop.set()
        self._signal_bg_collector_wake()
        task = self._bg_collector_task
        self._bg_collector_task = None
        if task and not task.done():
            try:
                await asyncio.wait_for(task, timeout=15.0)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            except (asyncio.CancelledError, Exception):
                pass

    async def _pause_bg_tick_collector(self) -> None:
        """Yield the market hub and tick store before live mode or instrument switch."""
        self._bg_collector_paused = True
        self._signal_bg_collector_wake()
        task = self._bg_collector_task
        idle = self._bg_collector_idle
        if task and not task.done() and idle is not None:
            try:
                await asyncio.wait_for(idle.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for background tick collector to pause")

    def _resume_bg_tick_collector(self) -> None:
        """Allow the background tick collector to resume when live mode is inactive."""
        self._bg_collector_paused = False
        self._signal_bg_collector_wake()

    async def _wait_bg_collector_retry(self, seconds: float) -> None:
        stop_ev = self._bg_collector_stop
        wake_ev = self._bg_collector_wake
        if stop_ev is None or wake_ev is None:
            await asyncio.sleep(seconds)
            return
        wake_ev.clear()
        if stop_ev.is_set():
            return
        stop_task = asyncio.create_task(stop_ev.wait())
        wake_task = asyncio.create_task(wake_ev.wait())
        try:
            await asyncio.wait(
                {stop_task, wake_task},
                timeout=seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for t in (stop_task, wake_task):
                if not t.done():
                    t.cancel()
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

    async def _bg_tick_collector_loop(self) -> None:
        """Persist live Topstep trades whenever main.py is up and futures are open.

        Runs regardless of whether the trading strategy is stopped, paused, or
        running a replay/test. Yields cleanly while live strategy mode owns the
        SignalR market hub and LiveTickStore so ticks are never duplicated.
        """
        stop_ev = self._bg_collector_stop
        idle_ev = self._bg_collector_idle
        assert stop_ev is not None and idle_ev is not None

        backoff = BG_COLLECTOR_BACKOFF_MIN_SEC
        while not stop_ev.is_set():
            if not ENABLE_BG_TICK_COLLECTOR:
                idle_ev.set()
                await self._set_bg_collector_status(
                    state="disabled",
                    collecting=False,
                    contract_id=None,
                    error=None,
                )
                await self._wait_bg_collector_retry(BG_COLLECTOR_IDLE_POLL_SEC)
                continue

            if not TOPSTEP_USERNAME or not TOPSTEP_API_KEY:
                idle_ev.set()
                await self._set_bg_collector_status(
                    state="disabled",
                    collecting=False,
                    contract_id=None,
                    error="Topstep credentials not configured",
                )
                await self._wait_bg_collector_retry(BG_COLLECTOR_IDLE_POLL_SEC)
                continue

            if self._bg_collector_paused or (self.running and self.mode == "live"):
                idle_ev.set()
                await self._set_bg_collector_status(
                    state="live_strategy" if (self.running and self.mode == "live") else "paused",
                    collecting=False,
                    contract_id=self.contract_id if (self.running and self.mode == "live") else None,
                    error=None,
                )
                await self._wait_bg_collector_retry(BG_COLLECTOR_IDLE_POLL_SEC)
                continue

            if not is_futures_market_open():
                idle_ev.set()
                await self._set_bg_collector_status(
                    state="market_closed",
                    collecting=False,
                    contract_id=None,
                    error=None,
                )
                await self._wait_bg_collector_retry(BG_COLLECTOR_IDLE_POLL_SEC)
                continue

            idle_ev.clear()
            bg_hub: Optional[TopstepMarketHub] = None
            bg_store: Optional[LiveTickStore] = None
            connected_at: Optional[float] = None
            needs_backoff = False
            try:
                active_instrument = INSTRUMENT
                await self._set_bg_collector_status(
                    state="starting",
                    collecting=False,
                    instrument=active_instrument,
                    contract_id=None,
                    error=None,
                )
                client = await self.ensure_topstep()
                if not await client.session_healthy():
                    ok = await client.authenticate()
                    if not ok:
                        raise RuntimeError("TopstepX authentication failed")

                contract = await client.resolve_contract(
                    contract_id=TOPSTEP_CONTRACT_ID or None,
                    search_text=TOPSTEP_SYMBOL_SEARCH,
                    live=TOPSTEP_CONTRACT_LIVE,
                )
                contract_id = contract["id"]

                # Re-check yield/shutdown conditions after async network calls
                if (
                    stop_ev.is_set()
                    or self._bg_collector_paused
                    or (self.running and self.mode == "live")
                    or INSTRUMENT != active_instrument
                    or not is_futures_market_open()
                ):
                    continue

                bg_store = LiveTickStore(active_instrument)
                if self._bg_atr_5m_instrument != active_instrument:
                    self.bg_atr_5m.reset()
                    self._bg_atr_5m_instrument = active_instrument
                await self._seed_atr_5m_tracker(
                    self.bg_atr_5m, client, contract_id
                )
                bg_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
                self._bg_queue = bg_queue
                loop = asyncio.get_running_loop()
                bg_hub = TopstepMarketHub(
                    token_factory=lambda: client.token,
                    contract_id=contract_id,
                    event_queue=bg_queue,
                    loop=loop,
                    hub_url=TOPSTEP_RTC_URL,
                    subscribe_quotes=False,
                )
                await asyncio.to_thread(bg_hub.start)
                connected_at = loop.time()
                last_flush = connected_at
                last_health = connected_at
                dirty = False

                logger.info(
                    "Background tick collector active on %s (%s)",
                    active_instrument.upper(),
                    contract_id,
                )
                await self._set_bg_collector_status(
                    state="collecting",
                    collecting=True,
                    instrument=active_instrument,
                    contract_id=contract_id,
                    error=None,
                )

                while (
                    not stop_ev.is_set()
                    and not self._bg_collector_paused
                    and not (self.running and self.mode == "live")
                    and INSTRUMENT == active_instrument
                    and is_futures_market_open()
                ):
                    try:
                        event = await asyncio.wait_for(
                            bg_queue.get(), timeout=1.0
                        )
                    except asyncio.TimeoutError:
                        event = None

                    if event:
                        kind = event[0]
                        if kind == "wakeup":
                            continue
                        if kind == "hub_lost":
                            reason = str(
                                event[1] if len(event) > 1 else "hub_lost"
                            )
                            logger.warning(
                                "Background tick collector hub lost: %s",
                                reason,
                            )
                            await self._set_bg_collector_status(
                                state="reconnecting",
                                collecting=False,
                                instrument=active_instrument,
                                contract_id=contract_id,
                                error=reason,
                            )
                            needs_backoff = True
                            break
                        if kind == "trade":
                            trade = trade_from_payload(event[2])
                            if trade:
                                try:
                                    bg_store.append(
                                        ts_100ns=timestamp_100ns(trade.timestamp),
                                        price_ticks=int(trade.price_ticks),
                                        volume=max(1, int(trade.volume)),
                                        ts=trade.timestamp,
                                    )
                                    self._bg_collector_status["ticks_saved"] = (
                                        int(
                                            self._bg_collector_status.get(
                                                "ticks_saved", 0
                                            )
                                        )
                                        + 1
                                    )
                                    self._bg_collector_status["last_tick_at"] = (
                                        trade.timestamp.isoformat()
                                    )
                                    dirty = True
                                    if self.bg_atr_5m.add_tick(
                                        int(trade.price_ticks), trade.timestamp
                                    ):
                                        await self._broadcast_bg_collector_status()
                                except OSError as exc:
                                    logger.warning(
                                        "Background tick append failed: %s",
                                        exc,
                                    )

                    now_t = loop.time()
                    if dirty and (now_t - last_flush) >= BG_COLLECTOR_FLUSH_SEC:
                        try:
                            bg_store.flush()
                        except OSError as exc:
                            logger.warning("Background tick flush failed: %s", exc)
                        dirty = False
                        last_flush = now_t

                    if (now_t - last_health) >= SESSION_HEALTH_INTERVAL_SEC:
                        healthy = await client.session_healthy()
                        last_health = loop.time()
                        if not healthy:
                            logger.warning(
                                "Background tick collector session unhealthy; reconnecting"
                            )
                            await self._set_bg_collector_status(
                                state="reconnecting",
                                collecting=False,
                                instrument=active_instrument,
                                contract_id=contract_id,
                                error="Topstep session expired",
                            )
                            needs_backoff = True
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background tick collector error: %s", exc)
                await self._set_bg_collector_status(
                    state="error",
                    collecting=False,
                    contract_id=None,
                    error=str(exc),
                )
                needs_backoff = True
            finally:
                self._bg_queue = None
                if bg_hub is not None:
                    try:
                        await asyncio.to_thread(bg_hub.stop)
                    except Exception:
                        pass
                if bg_store is not None:
                    try:
                        bg_store.flush()
                        bg_store.close()
                    except OSError:
                        pass
                idle_ev.set()

            if needs_backoff and not stop_ev.is_set() and not self._bg_collector_paused:
                if connected_at is not None and (
                    asyncio.get_running_loop().time() - connected_at
                ) >= 30.0:
                    backoff = BG_COLLECTOR_BACKOFF_MIN_SEC
                await self._wait_bg_collector_retry(backoff)
                backoff = min(backoff * 2.0, BG_COLLECTOR_BACKOFF_MAX_SEC)
            else:
                backoff = BG_COLLECTOR_BACKOFF_MIN_SEC

    async def stop_async(self, resume_bg: bool = True):
        """Stop the active loop and market hub without blocking the loop."""
        if self.diag and self.running:
            self.diag.info("session_stop", mode=self.mode)
        if not resume_bg:
            self._suppress_bg_resume = True
        self.running = False
        if self.tick_store:
            try:
                self.tick_store.flush()
                self.tick_store.close()
            except OSError:
                pass
            self.tick_store = None

        task = self.replay_task
        self.replay_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        hub = self.market_hub
        self.market_hub = None
        if hub:
            try:
                await asyncio.to_thread(hub.stop)
            except Exception:
                pass

        if resume_bg:
            self._suppress_bg_resume = False
            self._resume_bg_tick_collector()
            await self._broadcast_bg_collector_status()

    def stop(self):
        """Synchronous stop helper."""
        if self.diag and self.running:
            self.diag.info("session_stop", mode=self.mode)
        self.running = False
        if self.tick_store:
            try:
                self.tick_store.flush()
                self.tick_store.close()
            except OSError:
                pass
            self.tick_store = None
        if self.replay_task and not self.replay_task.done():
            self.replay_task.cancel()
        if self.market_hub:
            try:
                self.market_hub.stop()
            except Exception:
                pass
            self.market_hub = None
        self._suppress_bg_resume = False
        self._resume_bg_tick_collector()


manager = ConnectionManager()


# ============================================================================
# FastAPI App
# ============================================================================

shadow_service = ShadowService()


def _log_order_routing_mode(context: str = "startup") -> None:
    """Emit an unmistakable startup/live log line for broker order routing."""
    if TOPSTEP_ENABLE_ORDERS:
        logger.warning(
            "[%s] LIVE ORDERS ENABLED (TOPSTEP_ENABLE_ORDERS=true) — "
            "strategy actions will place real broker orders",
            context,
        )
    else:
        logger.info(
            "[%s] Paper/dry-run mode (TOPSTEP_ENABLE_ORDERS=false) — "
            "broker orders disabled",
            context,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _log_order_routing_mode("startup")
    manager.start_bg_tick_collector()
    yield
    await asyncio.to_thread(shadow_service.stop)
    await manager.stop_bg_tick_collector()
    await manager.stop_async(resume_bg=False)
    if manager.topstep:
        await manager.topstep.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            cmd = data.get("command")

            if cmd == "start":
                mode = data.get("mode")
                if mode is None:
                    mode = "test" if data.get("test_mode", True) else "live"
                try:
                    await manager.start_strategy(
                        mode=mode,
                        session_date=data.get("session_date"),
                        speed=data.get("speed", 50),
                        test_mode=data.get("test_mode"),
                        strategy_mode=data.get("strategy_mode"),
                    )
                    label = mode
                    if mode == "replay":
                        label = (
                            f"replay {data.get('session_date')} "
                            f"@ {data.get('speed', 50)}x"
                        )
                    await websocket.send_json({
                        "type": "status",
                        "message": f"Strategy started ({label})",
                    })
                except Exception as e:
                    manager.running = False
                    await websocket.send_json({
                        "type": "status",
                        "message": f"Start failed: {e}",
                    })

            elif cmd == "stop":
                await manager.stop_async()
                await websocket.send_json({
                    "type": "status",
                    "message": "Strategy stopped",
                })

            elif cmd == "update_profile":
                if manager.engine:
                    manager.engine.update_profile(
                        poc=price_to_ticks(float(data["poc"])),
                        vah=price_to_ticks(float(data["vah"])),
                        val=price_to_ticks(float(data["val"])),
                        ts=datetime.fromisoformat(data["timestamp"]),
                    )

            elif cmd == "status":
                if manager.engine:
                    await websocket.send_json({
                        "type": "status",
                        "data": manager._engine_status_with_broker(),
                    })

            elif cmd == "close_all":
                try:
                    result = await manager.close_all_positions()
                    await websocket.send_json({
                        "type": "close_all_result",
                        "data": result,
                        "message": (
                            "All positions closed"
                            if result.get("success")
                            else "Close-all finished with errors"
                        ),
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "status",
                        "message": f"Close all failed: {e}",
                    })

            elif cmd == "sync":
                try:
                    result = await manager.sync_broker_position(reason="manual")
                    await websocket.send_json({
                        "type": "sync_result",
                        "status": result.get("status"),
                        "reconciled": result.get("reconciled_actions", 0),
                        "message": (
                            "Broker sync: "
                            f"{(result.get('broker') or {}).get('note', 'ok')}"
                        ),
                        "data": result,
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "status",
                        "message": f"Broker sync failed: {e}",
                    })

            elif cmd == "update_runner":
                try:
                    price = float(data.get("price"))
                    result = await manager.update_runner_tp(price)
                    await websocket.send_json({
                        "type": "runner_update",
                        "price": result.get("price"),
                        "status": result.get("status"),
                        "broker": result.get("broker"),
                        "message": (
                            f"Runner TP → {result.get('price'):.2f}"
                            if result.get("success")
                            else result.get("error") or "Runner update failed"
                        ),
                        "success": result.get("success"),
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "status",
                        "message": f"Runner update failed: {e}",
                    })

            elif cmd == "set_atr_lookback":
                try:
                    raw = data.get("atr_pts", None)
                    atr_pts = None if raw is None or raw == "" else float(raw)
                    result = manager.set_atr_lookback(atr_pts)
                    pts = result.get("atr_pts")
                    tp1 = result.get("tp1_pts")
                    await websocket.send_json({
                        "type": "atr_lookback",
                        "success": True,
                        "atr_pts": pts,
                        "tp1_pts": tp1,
                        "status": result.get("status"),
                        "message": (
                            "5d ATR cleared"
                            if pts is None
                            else (
                                f"5d ATR {pts:.2f} pt → TP1 "
                                f"{(tp1 or 0):.2f} pt"
                            )
                        ),
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "status",
                        "message": f"ATR lookback update failed: {e}",
                    })

    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/api/sessions")
async def get_sessions(instrument: Optional[str] = None):
    """List local historical sessions available for replay."""
    inst = (instrument or INSTRUMENT).lower()
    sessions = list_sessions(instrument=inst)
    return {
        "success": True,
        "instrument": inst,
        "sessions_dir": str(SESSIONS_DIR),
        "datasets_dir": str(DATASETS_DIR),
        "count": len(sessions),
        "sessions": sessions,
        "champion": instrument_status(),
    }


@app.post("/api/strategy/start")
async def start_strategy_http(payload: StartStrategyRequest):
    """Start the engine. Live uses the current ATR file and other defaults."""
    try:
        await manager.start_strategy(
            mode=payload.mode,
            session_date=payload.session_date,
            speed=payload.speed,
            strategy_mode=payload.strategy_mode,
        )
        return {
            "success": True,
            "mode": payload.mode,
            "strategy_mode": STRATEGY_MODE,
        }
    except Exception as e:
        manager.running = False
        return {"success": False, "error": str(e)}


@app.get("/api/strategy/mode")
async def get_strategy_mode_api():
    """Current strategy mode (value_area | combine_vwap | xfa_breakout) and metadata."""
    return {"success": True, **instrument_status()}


@app.post("/api/strategy/mode")
async def set_strategy_mode_api(payload: StrategyModeRequest):
    """Switch active strategy mode. Blocked while a strategy is running."""
    if manager.running:
        return {
            "success": False,
            "error": "Stop the strategy before changing strategy mode",
        }
    try:
        info = apply_strategy_mode(
            payload.strategy_mode,
            size_scale=payload.size_scale,
        )
        return {"success": True, **info}
    except (KeyError, ValueError) as e:
        return {"success": False, "error": str(e)}


@app.get("/api/strategy/shadow")
def get_shadow_strategies(view: Optional[str] = None):
    """Simulated daily results for the strategies that are not selected."""
    active = STRATEGY_MODE
    others = [mode for mode in STRATEGY_MODE_ORDER if mode != active]
    control = {
        "cvd_slope": CVD_SLOPE_FILTER,
        "cvd_div": CVD_DIV_FILTER,
        "cvd_slope_secs": CVD_SLOPE_SECS,
        "cvd_div_secs": CVD_DIV_SECS,
    }
    replay = manager.shadow_replay
    try:
        if (
            view != "live"
            and manager.mode == "replay"
            and replay is not None
            and replay["instrument"] == INSTRUMENT
        ):
            config = {
                "source": "replay",
                "instrument": replay["instrument"],
                "date": replay["date"],
                "path": replay["path"],
                "run_id": replay["id"],
            }
            control["limit"] = replay["index"]
        else:
            instrument = INSTRUMENT
            day = latest_live_day(instrument, datetime.now(EASTERN))
            config = {
                "source": "live",
                "instrument": instrument,
                "date": day,
                "path": str(day_path(instrument, day).resolve()),
            }
        snap = shadow_service.get(config, control, modes=others)
    except Exception as exc:
        logger.exception("Could not load shadow strategy results")
        return {
            "success": False,
            "state": "error",
            "error": str(exc),
            "active_strategy": active,
            "strategies": [],
        }

    results = snap.get("results") or {}
    return {
        "success": True,
        "active_strategy": active,
        "source": config["source"],
        "date": config["date"],
        "instrument": config["instrument"],
        "state": snap.get("state", "loading"),
        "error": snap.get("error"),
        "first_tick": snap.get("first_tick"),
        "last_tick": snap.get("last_tick"),
        "partial_day": bool(snap.get("partial_day")),
        "strategies": [
            results.get(mode) or {
                "strategy_mode": mode,
                "label": get_strategy_mode(mode)["label"],
                "daily_pnl": None,
            }
            for mode in others
        ],
    }


@app.get("/api/tick-collector")
async def get_tick_collector_api():
    """Always-on market-hours tick recording status."""
    return {"success": True, **manager.bg_tick_collector_status()}


@app.get("/api/atr-5m")
async def get_atr_5m_api():
    """Informational past-hour 5-minute ATR snapshot."""
    return {
        "success": True,
        "instrument": INSTRUMENT,
        **manager.current_atr_5m_snapshot(),
    }


@app.get("/api/strategy/instrument")
async def get_instrument_api():
    return {"success": True, **instrument_status()}


@app.post("/api/strategy/instrument")
async def set_instrument_api(payload: InstrumentRequest):
    """Switch MNQ/MES geometry, enabled set, and/or lot size scale.

    Blocked while a strategy is running.
    """
    if manager.running:
        return {
            "success": False,
            "error": "Stop the strategy before changing instrument / size",
        }
    await manager._pause_bg_tick_collector()
    try:
        info = apply_instrument_profile(
            payload.instrument,
            enabled=payload.enabled,
            size_scale=payload.size_scale,
        )
        if payload.size_scale is not None:
            _save_strategy_mode(STRATEGY_MODE, SIZE_SCALE)
        if manager._bg_atr_5m_instrument != INSTRUMENT:
            manager.bg_atr_5m.reset()
            manager._bg_atr_5m_instrument = INSTRUMENT
        # Clear Topstep client so next live start / bg collector re-resolves contract
        if manager.topstep:
            try:
                await manager.topstep.close()
            except Exception:
                pass
            manager.topstep = None
            manager.contract_id = None
        return {"success": True, **info}
    except (KeyError, ValueError) as e:
        return {"success": False, "error": str(e)}
    finally:
        manager._resume_bg_tick_collector()


@app.get("/api/account")
async def get_account():
    """Get TopstepX account info via POST /api/Account/search."""
    try:
        client = await manager.ensure_topstep()
        return await client.get_account()
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/positions")
async def get_positions():
    """List open positions via POST /api/Position/searchOpen."""
    try:
        client = await manager.ensure_topstep()
        positions = await client.search_open_positions()
        return {
            "success": True,
            "positions": positions,
            "accountId": client.account_id,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/positions/sync")
async def sync_positions():
    """Reconcile engine state with Topstep open positions."""
    try:
        return await manager.sync_broker_position(reason="api")
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/positions/close-all")
async def close_all_positions():
    """Flatten all open positions (engine + broker)."""
    try:
        return await manager.close_all_positions()
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/trade/runner-tp")
async def update_runner_tp(payload: RunnerTPRequest):
    """Update runner take-profit price: {\"price\": 26350.25}."""
    try:
        return await manager.update_runner_tp(payload.price)
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/strategy/prior-session")
async def get_prior_session():
    """Prior RTH value area and range, plus today's open gap label."""
    try:
        return manager.get_prior_session()
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/strategy/prior-session")
async def set_prior_session(payload: PriorSessionRequest):
    """Set or clear yesterday's VAH, VAL, high, and low in points."""
    try:
        return manager.set_prior_session(
            payload.vah,
            payload.val,
            payload.high,
            payload.low,
            payload.clear,
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/strategy/atr-lookback")
async def get_atr_lookback():
    """Current manual/auto 5-day mean ATR and implied TP1."""
    try:
        return manager.get_atr_lookback()
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/strategy/atr-lookback")
async def set_atr_lookback(payload: AtrLookbackRequest):
    """Set manual 5-day mean ATR in points (ATR(14) on 15m RTH). null clears."""
    try:
        return manager.set_atr_lookback(payload.atr_pts)
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/strategy/entries-paused")
async def set_entries_paused(payload: EntriesPausedRequest):
    """Pause or resume new entries without stopping the session."""
    try:
        return manager.set_entries_paused(payload.paused)
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/strategy/cvd")
async def get_cvd_filters():
    """CVD slope / divergence entry filter state."""
    try:
        return manager.get_cvd_filters()
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/strategy/cvd")
async def set_cvd_filters(payload: CvdFilterRequest):
    """Enable/disable CVD slope and/or divergence filters (default 5m windows)."""
    try:
        return manager.set_cvd_filters(
            slope_filter=payload.slope_filter,
            div_filter=payload.div_filter,
            slope_secs=payload.slope_secs,
            div_secs=payload.div_secs,
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/cloud-levels")
async def get_cloud_levels(instrument: Optional[str] = None, refresh: bool = False):
    """DroidSpy options cloud levels for chart overlay only (no strategy use)."""
    try:
        inst = (instrument or INSTRUMENT or "mnq").strip().lower()
        return await fetch_cloud_levels(inst, force=bool(refresh))
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "visual_only": True,
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)