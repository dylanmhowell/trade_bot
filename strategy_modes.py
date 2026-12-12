"""Strategy mode profiles and 1s-native developing VWAP / 30m TPO trackers.

Supports three selectable strategy modes:
  - value_area   : Existing MNQ/MES developing Value Area fade champion
  - combine_vwap : V5 — Developing RTH VWAP +/- 1.5 sigma breakout (1.0x ATR stop,
                   1.5x ATR target, max 2 trades/day, $1,450 daily profit cap)
  - xfa_breakout : P2b — 30m TPO Value Area breakout + VWAP side & 15m slope +
                   BE@+1R + developing VWAP trail to 16:00 ET + +1.5R 0.5x
                   house-money pyramid (unified stop -> +0.5R, 0R floor)
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, time as clock
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np

from backtest_va import build_value_area
from instruments import get_instrument

EASTERN = ZoneInfo("America/New_York")
RTH_START = clock(9, 30)
RTH_START_SECS = 9 * 3600 + 30 * 60
TPO_BRACKET_SECS = 30 * 60
VWAP_SLOPE_LAG_SECS = 15 * 60

MIN_STOP_TICKS = 16       # 4 pt floor
MAX_DYNAMIC_LOTS = 20     # hard contract safety cap

STRATEGY_MODE_ORDER: tuple[str, ...] = (
    "value_area",
    "combine_vwap",
    "xfa_breakout",
)

STRATEGY_MODES: dict[str, dict[str, Any]] = {
    "value_area": {
        "id": "value_area",
        "label": "Value Area",
        "short_label": "Value Area",
        "description": (
            "Developing tick VA fade: arm on POC cross, fade VAH short / VAL long; "
            "ATR5×0.75 TP1 + BE@TP1 + opp VA runner."
        ),
        "default_size_scale": 2,
        "entry_start": (10, 15),
        "entry_end": (15, 0),
        "add_cutoff": None,
        "no_friday": True,
        "max_daily_trades": 5,
        "daily_profit_cap_dollars": None,
        "min_atr5_pts": {"mnq": 0.0, "mes": 0.0},
        "risk_steps_by_instrument": {
            "mnq": (120.0, 240.0, 480.0, 720.0),
            "mes": (60.0, 120.0, 240.0, 480.0),
        },
        "uses_cvd": True,
        "uses_dynamic_atr_sizing": False,
    },
    "combine_vwap": {
        "id": "combine_vwap",
        "label": "Combine VWAP",
        "short_label": "Combine VWAP",
        "description": (
            "Topstep Combine mode: trade-through breakout across RTH VWAP ± 1.5σ; "
            "1.0× ATR5 stop, 1.5× ATR5 target, max 2 trades/day, $1,450 daily profit cap."
        ),
        "default_size_scale": 2,  # $350 risk on MNQ (higher 16-yr $50k Combine pass rate than $500)
        "entry_start": (10, 15),
        "entry_end": (15, 0),
        "add_cutoff": None,
        "no_friday": False,
        "max_daily_trades": 2,
        "daily_profit_cap_dollars": 1450.0,
        "sigma_mult": 1.5,
        "stop_atr_mult": 1.0,
        "target_atr_mult": 1.5,
        "min_band_atr_mult": 0.4,
        "min_atr5_pts": {"mnq": 12.0, "mes": 4.8},
        "risk_steps_by_instrument": {
            "mnq": (240.0, 350.0, 500.0, 650.0),
            "mes": (150.0, 250.0, 350.0, 500.0),
        },
        "uses_cvd": False,
        "uses_dynamic_atr_sizing": True,
    },
    "xfa_breakout": {
        "id": "xfa_breakout",
        "label": "XFA Breakout",
        "short_label": "XFA Breakout",
        "description": (
            "Funded XFA mode: 30m TPO VA breakout aligned with RTH VWAP & 15m slope; "
            "1.0× ATR5 stop, BE + VWAP trail to 16:00 ET, +1.5R 0.5× pyramid (stop → +0.5R)."
        ),
        "default_size_scale": 3,  # $400 risk on MNQ (XFA optimal $240-$400)
        "entry_start": (10, 15),
        "entry_end": (14, 0),
        "add_cutoff": (14, 0),
        "no_friday": False,
        "max_daily_trades": 2,
        "daily_profit_cap_dollars": None,
        "stop_atr_mult": 1.0,
        "min_poc_atr_mult": 0.5,
        "be_atr_mult": 1.0,
        "pyramid_trigger_atr_mult": 1.5,
        "pyramid_stop_floor_atr_mult": 0.5,
        "pyramid_size_frac": 0.5,
        "min_atr5_pts": {"mnq": 12.0, "mes": 4.8},
        "risk_steps_by_instrument": {
            "mnq": (150.0, 240.0, 400.0, 550.0),
            "mes": (100.0, 200.0, 300.0, 450.0),
        },
        "uses_cvd": False,
        "uses_dynamic_atr_sizing": True,
    },
}


def normalize_strategy_mode(mode: Optional[str]) -> str:
    key = (mode or "value_area").strip().lower()
    if key not in STRATEGY_MODES:
        raise KeyError(
            f"Unknown strategy_mode {mode!r}; choose from {list(STRATEGY_MODE_ORDER)}"
        )
    return key


def get_strategy_mode(mode: str) -> dict[str, Any]:
    return dict(STRATEGY_MODES[normalize_strategy_mode(mode)])


def risk_steps_for_mode(mode: str, instrument: str) -> tuple[float, ...]:
    cfg = get_strategy_mode(mode)
    inst = (instrument or "mnq").strip().lower()
    table = cfg["risk_steps_by_instrument"]
    return tuple(float(x) for x in table.get(inst, table["mnq"]))


def target_risk_for_mode(mode: str, instrument: str, scale: int) -> float:
    steps = risk_steps_for_mode(mode, instrument)
    idx = max(1, min(len(steps), int(scale))) - 1
    return float(steps[idx])


def min_atr5_ticks_for_mode(mode: str, instrument: str) -> int:
    cfg = get_strategy_mode(mode)
    inst = (instrument or "mnq").strip().lower()
    pts = float(cfg.get("min_atr5_pts", {}).get(inst, 0.0))
    return int(round(pts * 4.0))


def dynamic_lots_for_atr_risk(
    instrument: str,
    target_risk_dollars: float,
    atr5_ticks: Optional[int],
    stop_atr_mult: float = 1.0,
) -> dict[str, Any]:
    """Compute MNQ/MES contract count from dollar risk and ATR-scaled stop."""
    inst = get_instrument(instrument)
    tick_cents = int(inst["tick_cents"])
    point_value = float(inst["point_value_cents"]) / 100.0
    if atr5_ticks is None or atr5_ticks <= 0:
        stop_ticks = max(MIN_STOP_TICKS, int(round(float(inst["stop_pts"]) * 4.0)))
        atr_ready = False
    else:
        stop_ticks = max(MIN_STOP_TICKS, int(round(float(atr5_ticks) * float(stop_atr_mult))))
        atr_ready = True

    per_lot_dollars = (stop_ticks * tick_cents) / 100.0
    if per_lot_dollars <= 0:
        lots = 1
    else:
        lots = int(round(float(target_risk_dollars) / per_lot_dollars))
    lots = max(1, min(MAX_DYNAMIC_LOTS, lots))
    return {
        "lots": lots,
        "stop_ticks": stop_ticks,
        "stop_pts": stop_ticks / 4.0,
        "per_lot_risk_dollars": round(per_lot_dollars, 2),
        "actual_risk_dollars": round(lots * per_lot_dollars, 2),
        "point_value_dollars": point_value,
        "atr_ready": atr_ready,
    }


def pyramid_add_lots(base_qty: int, frac: float = 0.5) -> int:
    """Floor house-money pyramid add size so unified stop at +0.5R keeps >= 0R floor.

    Examples (frac=0.5): 1 -> 0 (skip add), 2 -> 1 (0R), 3 -> 1 (+0.5R), 4 -> 2 (0R).
    """
    qty = int(base_qty)
    if qty <= 1 or float(frac) <= 0.0:
        return 0
    return int(math.floor(qty * float(frac)))


def list_strategy_modes(instrument: str) -> list[dict[str, Any]]:
    """Metadata list for frontend mode switcher."""
    out = []
    for mid in STRATEGY_MODE_ORDER:
        cfg = STRATEGY_MODES[mid]
        steps = list(risk_steps_for_mode(mid, instrument))
        out.append({
            "id": mid,
            "label": cfg["label"],
            "short_label": cfg["short_label"],
            "description": cfg["description"],
            "default_size_scale": int(cfg["default_size_scale"]),
            "risk_steps_dollars": steps,
            "daily_profit_cap_dollars": cfg["daily_profit_cap_dollars"],
            "max_daily_trades": int(cfg["max_daily_trades"]),
            "no_friday": bool(cfg["no_friday"]),
            "uses_cvd": bool(cfg["uses_cvd"]),
            "uses_dynamic_atr_sizing": bool(cfg["uses_dynamic_atr_sizing"]),
        })
    return out


class DevelopingVwapTracker:
    """Incremental RTH VWAP, volume-weighted standard deviation, and 15m slope."""

    def __init__(self, slope_lag_secs: int = VWAP_SLOPE_LAG_SECS):
        self.slope_lag_secs = int(slope_lag_secs)
        self.session_date: Optional[str] = None
        self.sum_v: float = 0.0
        self.sum_pv: float = 0.0
        self.sum_p2v: float = 0.0
        self.vwap_ticks: float = 0.0
        self.std_ticks: float = 0.0
        self.slope: int = 0
        self.samples: int = 0
        # Deque of (epoch_secs, vwap_ticks) sampled at 1-second resolution
        self._history: deque[tuple[int, float]] = deque()
        self._last_hist_sec: Optional[int] = None

    def reset(self) -> None:
        self.sum_v = 0.0
        self.sum_pv = 0.0
        self.sum_p2v = 0.0
        self.vwap_ticks = 0.0
        self.std_ticks = 0.0
        self.slope = 0
        self.samples = 0
        self._history.clear()
        self._last_hist_sec = None

    def maybe_roll_day(self, ts: datetime) -> None:
        day = ts.astimezone(EASTERN).date().isoformat()
        if self.session_date != day:
            self.session_date = day
            self.reset()

    def _update(self, tp_ticks: float, volume: int, ts: datetime) -> None:
        self.maybe_roll_day(ts)
        v = float(volume) if volume > 0 else 1.0
        self.sum_v += v
        self.sum_pv += tp_ticks * v
        self.sum_p2v += tp_ticks * tp_ticks * v
        self.samples += 1

        vw = self.sum_pv / self.sum_v
        var = self.sum_p2v / self.sum_v - vw * vw
        self.vwap_ticks = vw
        self.std_ticks = float(var ** 0.5) if var > 0.0 else 0.0

        sec = int(ts.timestamp())
        if self._last_hist_sec != sec:
            self._history.append((sec, vw))
            self._last_hist_sec = sec
        else:
            # Update latest second sample in place
            self._history[-1] = (sec, vw)

        cutoff = sec - self.slope_lag_secs
        while len(self._history) > 1 and self._history[1][0] <= cutoff:
            self._history.popleft()

        if self._history:
            ref_vw = self._history[0][1]
            if vw > ref_vw + 0.5:
                self.slope = 1
            elif vw < ref_vw - 0.5:
                self.slope = -1
            else:
                self.slope = 0

    def add_tick(self, price_ticks: int, volume: int, ts: datetime) -> None:
        self._update(float(price_ticks), max(1, int(volume)), ts)

    def add_bar(
        self,
        high_ticks: int,
        low_ticks: int,
        close_ticks: int,
        volume: int,
        ts: datetime,
    ) -> None:
        tp = (float(high_ticks) + float(low_ticks) + float(close_ticks)) / 3.0
        self._update(tp, max(1, int(volume)), ts)

    def band_ticks(self, sigma_mult: float = 1.5) -> tuple[int, int]:
        if self.samples <= 0 or self.vwap_ticks <= 0.0 or self.std_ticks <= 0.0:
            return 0, 0
        hi = int(round(self.vwap_ticks + sigma_mult * self.std_ticks))
        lo = int(round(self.vwap_ticks - sigma_mult * self.std_ticks))
        return hi, lo

    def band_dist_ticks(self, sigma_mult: float = 1.5) -> int:
        if self.samples <= 0 or self.std_ticks <= 0.0:
            return 0
        return int(round(sigma_mult * self.std_ticks))

    def snapshot(self, sigma_mult: float = 1.5) -> Optional[dict[str, Any]]:
        if self.samples <= 0 or self.vwap_ticks <= 0.0:
            return None
        hi, lo = self.band_ticks(sigma_mult)
        return {
            "vwap": round(self.vwap_ticks / 4.0, 2),
            "std_pts": round(self.std_ticks / 4.0, 2),
            "upper": round(hi / 4.0, 2) if hi > 0 else None,
            "lower": round(lo / 4.0, 2) if lo > 0 else None,
            "sigma_mult": float(sigma_mult),
            "band_dist_pts": round((sigma_mult * self.std_ticks) / 4.0, 2),
            "slope": int(self.slope),
            "samples": int(self.samples),
        }


class DevelopingTpoProfile:
    """Developing 30-minute Market Profile TPO Value Area (tick-exact on 1s OHLC)."""

    def __init__(self, initial_pad: int = 2000):
        self.initial_pad = int(initial_pad)
        self.session_date: Optional[str] = None
        self.base: int = 0
        self.size: int = 0
        self.tpo: Optional[np.ndarray] = None
        self.last_br: Optional[np.ndarray] = None
        self.total: int = 0
        self.low: int = 0
        self.high: int = -1
        self.poc: int = 0
        self.vah: int = 0
        self.val: int = 0
        self.current_bracket: int = -1

    def reset(self) -> None:
        self.base = 0
        self.size = 0
        self.tpo = None
        self.last_br = None
        self.total = 0
        self.low = 0
        self.high = -1
        self.poc = 0
        self.vah = 0
        self.val = 0
        self.current_bracket = -1

    def maybe_roll_day(self, ts: datetime) -> None:
        day = ts.astimezone(EASTERN).date().isoformat()
        if self.session_date != day:
            self.session_date = day
            self.reset()

    def _ensure_capacity(self, lo_ticks: int, hi_ticks: int) -> None:
        if self.tpo is None:
            self.base = max(0, lo_ticks - self.initial_pad)
            self.size = (hi_ticks - self.base) + self.initial_pad + 1
            self.tpo = np.zeros(self.size, dtype=np.int64)
            self.last_br = np.full(self.size, -1, dtype=np.int8)
            self.low = self.size
            self.high = -1
            return

        if lo_ticks >= self.base and hi_ticks < self.base + self.size:
            return

        old_base = self.base
        old_size = self.size
        new_base = min(old_base, max(0, lo_ticks - self.initial_pad))
        new_top = max(old_base + old_size, hi_ticks + self.initial_pad + 1)
        new_size = new_top - new_base
        shift = old_base - new_base

        new_tpo = np.zeros(new_size, dtype=np.int64)
        new_br = np.full(new_size, -1, dtype=np.int8)
        new_tpo[shift : shift + old_size] = self.tpo
        new_br[shift : shift + old_size] = self.last_br

        self.base = new_base
        self.size = new_size
        self.tpo = new_tpo
        self.last_br = new_br
        if self.high >= 0:
            self.low += shift
            self.high += shift
        else:
            self.low = new_size

    def _bracket_id(self, ts: datetime) -> int:
        et = ts.astimezone(EASTERN)
        sec = et.hour * 3600 + et.minute * 60 + et.second
        br = (sec - RTH_START_SECS) // TPO_BRACKET_SECS
        return max(0, min(12, int(br)))

    def add_range(
        self, low_ticks: int, high_ticks: int, ts: datetime
    ) -> Optional[tuple[int, int, int]]:
        self.maybe_roll_day(ts)
        lo = int(low_ticks)
        hi = int(high_ticks)
        if hi < lo:
            lo, hi = hi, lo
        if lo <= 0:
            return None

        self._ensure_capacity(lo, hi)
        assert self.tpo is not None and self.last_br is not None

        br = self._bracket_id(ts)
        self.current_bracket = br
        bl = lo - self.base
        bh = hi - self.base

        # Vectorized check for ticks not yet marked in this 30m bracket
        sl = slice(bl, bh + 1)
        fresh = self.last_br[sl] != br
        if not np.any(fresh):
            return (self.poc, self.vah, self.val) if self.poc > 0 else None

        fresh_count = int(np.count_nonzero(fresh))
        self.last_br[sl][fresh] = br
        self.tpo[sl][fresh] += 1
        self.total += fresh_count
        if bl < self.low:
            self.low = bl
        if bh > self.high:
            self.high = bh

        # Recompute TPO POC (highest TPO count, tie-break closest to range midpoint)
        active = self.tpo[self.low : self.high + 1]
        max_cnt = int(active.max())
        candidates = np.flatnonzero(active == max_cnt) + self.low
        mid = 0.5 * (self.low + self.high)
        best_b = int(candidates[int(np.argmin(np.abs(candidates - mid)))])

        alo, ahi = build_value_area(
            self.tpo, self.low, self.high, best_b, self.total
        )
        self.poc = best_b + self.base
        self.val = int(alo) + self.base
        self.vah = int(ahi) + self.base
        return (self.poc, self.vah, self.val)

    def add_tick(self, price_ticks: int, ts: datetime) -> Optional[tuple[int, int, int]]:
        return self.add_range(price_ticks, price_ticks, ts)

    def snapshot(self) -> Optional[dict[str, Any]]:
        if self.poc <= 0:
            return None
        return {
            "poc": round(self.poc / 4.0, 2),
            "vah": round(self.vah / 4.0, 2),
            "val": round(self.val / 4.0, 2),
            "total_tpos": int(self.total),
            "bracket": int(self.current_bracket),
        }


class RollingFiveMinAtrTracker:
    """Rolling past-hour 5-minute Average True Range (informational indicator).

    Builds 5-minute OHLC bars from ticks or sub-/equal-interval bars and
    computes the mean True Range across completed 5-minute bars within the
    past 60 minutes (up to 12 completed bars).
    """

    def __init__(self, bar_secs: int = 300, window_secs: int = 3600):
        self.bar_secs = int(bar_secs)
        self.window_secs = int(window_secs)
        self.window_bars = max(1, self.window_secs // self.bar_secs)
        self._bar_bucket: Optional[int] = None
        self._bar_high: int = 0
        self._bar_low: int = 0
        self._bar_close: int = 0
        self._prev_close: Optional[int] = None
        self._prev_bucket: Optional[int] = None
        self._completed: deque[tuple[int, float]] = deque()

    def reset(self) -> None:
        self._bar_bucket = None
        self._bar_high = 0
        self._bar_low = 0
        self._bar_close = 0
        self._prev_close = None
        self._prev_bucket = None
        self._completed.clear()

    def _compute_tr(
        self,
        bucket: int,
        high_ticks: int,
        low_ticks: int,
        prev_close: Optional[int],
        prev_bucket: Optional[int],
    ) -> float:
        hl = float(high_ticks - low_ticks)
        if (
            prev_close is not None
            and prev_bucket is not None
            and 0 < (bucket - prev_bucket) <= self.window_secs
        ):
            return float(
                max(hl, abs(high_ticks - prev_close), abs(low_ticks - prev_close))
            )
        return hl

    def _close_current_bar(self) -> None:
        if self._bar_bucket is None:
            return
        tr = self._compute_tr(
            self._bar_bucket,
            self._bar_high,
            self._bar_low,
            self._prev_close,
            self._prev_bucket,
        )
        self._completed.append((self._bar_bucket, tr))
        self._prev_close = self._bar_close
        self._prev_bucket = self._bar_bucket
        self._bar_bucket = None

    def _prune(self, ref_bucket: int) -> None:
        cutoff = ref_bucket - self.window_secs
        while self._completed and self._completed[0][0] < cutoff:
            self._completed.popleft()

    def add_bar(
        self,
        high_ticks: int,
        low_ticks: int,
        close_ticks: int,
        ts: datetime,
    ) -> bool:
        """Fold a tick or OHLC bar into the 5m bar tracker.

        Returns True when this update closed a prior 5m bar.
        """
        hi = int(high_ticks)
        lo = int(low_ticks)
        cl = int(close_ticks)
        if hi < lo:
            lo, hi = hi, lo
        if hi <= 0 or lo <= 0:
            return False

        sec = int(ts.timestamp())
        bucket = (sec // self.bar_secs) * self.bar_secs
        closed_bar = False

        if self._bar_bucket is not None:
            if bucket < self._bar_bucket - self.window_secs:
                self.reset()
            elif bucket < self._bar_bucket:
                return False

        if self._bar_bucket is None:
            self._bar_bucket = bucket
            self._bar_high = hi
            self._bar_low = lo
            self._bar_close = cl
        elif bucket > self._bar_bucket:
            self._close_current_bar()
            closed_bar = True
            self._bar_bucket = bucket
            self._bar_high = hi
            self._bar_low = lo
            self._bar_close = cl
        else:
            if hi > self._bar_high:
                self._bar_high = hi
            if lo < self._bar_low:
                self._bar_low = lo
            self._bar_close = cl

        self._prune(bucket)
        return closed_bar

    def add_tick(self, price_ticks: int, ts: datetime) -> bool:
        px = int(price_ticks)
        return self.add_bar(px, px, px, ts)

    @property
    def bar_count(self) -> int:
        return len(self._completed)

    def snapshot(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """Non-mutating snapshot of past-hour 5m ATR."""
        if now is not None:
            ref_bucket = (int(now.timestamp()) // self.bar_secs) * self.bar_secs
            cutoff = ref_bucket - self.window_secs
            trs = [tr for b, tr in self._completed if cutoff <= b < ref_bucket]
            cur_range: Optional[float] = None
            if self._bar_bucket is not None:
                if cutoff <= self._bar_bucket < ref_bucket:
                    trs.append(
                        self._compute_tr(
                            self._bar_bucket,
                            self._bar_high,
                            self._bar_low,
                            self._prev_close,
                            self._prev_bucket,
                        )
                    )
                elif self._bar_bucket == ref_bucket:
                    cur_range = (self._bar_high - self._bar_low) / 4.0
        else:
            trs = [tr for _, tr in self._completed]
            cur_range = (
                (self._bar_high - self._bar_low) / 4.0
                if self._bar_bucket is not None
                else None
            )

        n = len(trs)
        avg_ticks = (sum(trs) / float(n)) if n > 0 else None
        return {
            "pts": round(avg_ticks / 4.0, 2) if avg_ticks is not None else None,
            "ticks": round(avg_ticks, 2) if avg_ticks is not None else None,
            "bars": n,
            "window_bars": self.window_bars,
            "warm": n >= self.window_bars,
            "bar_minutes": self.bar_secs // 60,
            "window_minutes": self.window_secs // 60,
            "current_bar_range_pts": (
                round(cur_range, 2) if cur_range is not None else None
            ),
        }
