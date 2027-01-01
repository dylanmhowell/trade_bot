"""Offline SwingArm Grid v3.4 engine for MNQ 1s/tick research.

Faithful to the live bot's signal clock (15s bars) and campaign geometry.
Fill model is research-grade: resting limit parks/TPs fill on last-print
(or 1s last) touch at their exact limit price (0 slippage); market-style fills
(seed entries, stops, server stops, daily kill / hard cap, and session/EOF
flattens) apply ``slip_ticks`` (default ``STOP_SLIP_TICKS = 1``) adverse
slippage. No broker queue / API lag.

Profiles:
  live_dash  — dials from the running dashboard screenshot
  stock_v34  — dataclass defaults in swingarm_grid v3.4
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta, time as dtime, timezone
from typing import Deque, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

try:
    from numba import njit as _njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _njit = None
    _HAS_NUMBA = False

CT = ZoneInfo("America/Chicago")
UTC = timezone.utc

BAR_SECONDS = 15
ATR_LEN = 10
TICK_SIZE = 0.25
POINT_VALUE = 2.0  # MNQ $/pt
COMMISSION_PER_SIDE = 0.50
STOP_SLIP_TICKS = 1  # Adverse slippage on market/stop/flatten fills (matches sweep.py)

NO_NEW_ENTRY_CT = dtime(14, 50)
FLATTEN_CT = dtime(15, 5)
REOPEN_CT = dtime(17, 0)

DEFAULT_NO_TRADE = [
    (18 * 60, 20 * 60),
    (1 * 60, 6 * 60),
    (8 * 60, 10 * 60 + 10),
    (12 * 60 + 35, 13 * 60 + 15),
    (15 * 60 + 40, 16 * 60),
]

_NO_TRADE_LUT = np.array(
    [
        any((s <= m < e) if s < e else (m >= s or m < e) for s, e in DEFAULT_NO_TRADE)
        for m in range(1440)
    ],
    dtype=np.bool_,
)
_EPOCH_ORDINAL = 719163  # date(1970, 1, 1).toordinal()
_NS_PER_DAY = 86_400_000_000_000
# Day rolls at 17:00 CT (REOPEN_CT); inputs are already CT-aware, so +7h is a
# fixed session-roll offset, not a timezone conversion.
_SESSION_ROLL_HOURS = 7
SESSION_ROLL_OFFSET = timedelta(hours=_SESSION_ROLL_HOURS)
_SEVEN_HOURS_NS = _SESSION_ROLL_HOURS * 3600 * 1_000_000_000
_NO_NEW_ENTRY_MIN = 14 * 60 + 50
_FLATTEN_MIN = 15 * 60 + 5
_REOPEN_MIN = 17 * 60

# Encoded constants shared with the Numba kernel
_BIAS_NONE = -1
_BIAS_MIXED = 0
_BIAS_UP = 1
_BIAS_DOWN = 2
_BIAS_STR = {
    _BIAS_NONE: None,
    _BIAS_MIXED: "MIXED",
    _BIAS_UP: "UP",
    _BIAS_DOWN: "DOWN",
}
_BIAS_CODE = {None: _BIAS_NONE, "MIXED": _BIAS_MIXED, "UP": _BIAS_UP, "DOWN": _BIAS_DOWN}
_CAMP_BIAS_STR = {
    -2: "n/a",
    -1: "warming",
    0: "MIXED",
    1: "UP",
    2: "DOWN",
}
_CAMP_BIAS_CODE = {"n/a": -2, "warming": -1, "MIXED": 0, "UP": 1, "DOWN": 2}

_KIND_CODES = {
    0: "seed",
    1: "park",
    2: "tp",
    3: "stop",
    4: "server_stop",
    5: "flatten",
    6: "daily_kill",
    7: "hard_cap",
}
_REASON_CODES = {
    0: "seed",
    1: "park",
    2: "tp",
    3: "stop",
    4: "server_stop",
    5: "flatten_session",
    6: "daily_kill",
    7: "hard_cap",
    8: "tp_flat",
}


@dataclass(frozen=True)
class SwingArmParams:
    grid_pts: float = 16.0
    tp_pts: float = 5.0
    max_lots: int = 2
    max_park_dist: float = 17.0
    arm_bars: int = 10
    stop_dollars: float = 50.0
    server_stop: float = 400.0
    daily_kill: float = 200.0
    soft_cap: float = 1200.0
    hard_cap: float = 1600.0
    bias_fast: int = 100
    bias_slow: int = 200
    bias_slope: int = 2
    bias_hold: int = 2
    follow_bias: int = 1
    reanchor_park: int = 0
    hl_cooldown: int = 5
    atr_max: float = 0.0
    pivot_left: int = 5
    pivot_right: int = 5
    pivot_cd: int = 2
    shorts_enabled: bool = True
    slip_ticks: int = STOP_SLIP_TICKS


PROFILES: Dict[str, SwingArmParams] = {
    "live_dash": SwingArmParams(
        grid_pts=5.0,
        tp_pts=7.0,
        max_lots=5,
        max_park_dist=12.0,
        arm_bars=11,
        stop_dollars=350.0,
        server_stop=450.0,
        daily_kill=1000.0,
        soft_cap=200.0,
        hard_cap=200.0,
        bias_fast=12,
        bias_slow=100,
        bias_slope=1,
        bias_hold=2,
        follow_bias=1,
        hl_cooldown=25,
        atr_max=122.0,
        pivot_left=3,
        pivot_right=3,
        pivot_cd=10,
    ),
    "stock_v34": SwingArmParams(),
}


def rt(price: float) -> float:
    return round(price / TICK_SIZE) * TICK_SIZE


def ticks_to_pts(ticks: float) -> float:
    return float(ticks) * TICK_SIZE


def hhmm_to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def minute_in_window(m: int, s: int, e: int) -> bool:
    return (s <= m < e) if s < e else (m >= s or m < e)


def session_day_id(dt: datetime) -> date:
    # Day rolls at 17:00 CT (REOPEN_CT); inputs are already CT-aware, so +7h
    # is a fixed offset, not a timezone conversion.
    return (dt + SESSION_ROLL_OFFSET).date()


def week_id(dt: datetime) -> Tuple[int, int]:
    # Week rolls with the 17:00 CT (REOPEN_CT) trading day boundary.
    return tuple((dt + SESSION_ROLL_OFFSET).date().isocalendar())[:2]


# Backwards-compatible aliases
session_id_ct = session_day_id
week_id_ct = week_id


def window_open_ct(dt: datetime) -> bool:
    t, wd = dt.time(), dt.weekday()
    if wd == 5:
        return False
    if wd == 6:
        return t >= REOPEN_CT
    if wd == 4:
        return t < FLATTEN_CT
    return not (FLATTEN_CT <= t < REOPEN_CT)


def entries_allowed_ct(dt: datetime) -> bool:
    t = dt.time()
    return not (NO_NEW_ENTRY_CT <= t < REOPEN_CT)


def ts_to_ct(ts_100ns: int) -> datetime:
    us = int(ts_100ns) // 10
    return datetime.fromtimestamp(us / 1_000_000.0, tz=UTC).astimezone(CT)


def no_trade_active(minute: int, windows: Sequence[Tuple[int, int]] = DEFAULT_NO_TRADE) -> bool:
    return any(minute_in_window(minute, s, e) for s, e in windows)


@dataclass
class Bar15:
    t_end_100ns: int
    o: float
    h: float
    l: float
    c: float


@dataclass
class Lot:
    entry: float
    tp: float
    direction: int


@dataclass
class FillRow:
    day: str
    ts_100ns: int
    kind: str  # seed|park|tp|stop|flatten|hard_cap
    side: str  # buy|sell
    price: float
    lots_after: int
    campaign_id: int
    pnl_dollars: float = 0.0
    commission: float = 0.0
    reason: str = ""


@dataclass
class CampaignRow:
    day: str
    campaign_id: int
    direction: str
    bias_at_seed: str
    seed_ts: int
    end_ts: int
    end_reason: str
    lots_max: int
    net_dollars: float
    commission: float
    n_tp: int
    n_park: int


@dataclass
class DayStats:
    day: str
    net_dollars: float = 0.0
    commission: float = 0.0
    campaigns: int = 0
    lots_traded: int = 0
    wins: int = 0
    losses: int = 0
    max_intraday_dd: float = 0.0
    max_day_start_dd: float = 0.0
    min_equity: float = 0.0


def _build_15s_bar_arrays(
    stamps: np.ndarray, prices_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 15s OHLC aggregation returning (t_end, o, h, l, c) arrays."""
    n = int(stamps.size)
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f
    sec = (stamps // 10_000_000).astype(np.int64)
    bucket = (sec // BAR_SECONDS) * BAR_SECONDS
    changes = np.flatnonzero(bucket[1:] != bucket[:-1]) + 1
    starts = np.empty(changes.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends = np.empty(starts.size, dtype=np.int64)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1
    t_ends = (bucket[starts] + BAR_SECONDS) * 10_000_000
    opens = prices_pts[starts]
    closes = prices_pts[ends]
    highs = np.maximum.reduceat(prices_pts, starts)
    lows = np.minimum.reduceat(prices_pts, starts)
    return t_ends, opens, highs, lows, closes


def build_15s_bars(stamps: np.ndarray, prices_pts: np.ndarray) -> List[Bar15]:
    """Aggregate last-prints into completed 15s OHLC bars (close = last print)."""
    t_ends, opens, highs, lows, closes = _build_15s_bar_arrays(stamps, prices_pts)
    return [
        Bar15(
            t_end_100ns=int(te),
            o=float(o),
            h=float(h),
            l=float(l),
            c=float(c),
        )
        for te, o, h, l, c in zip(
            t_ends.tolist(), opens.tolist(), highs.tolist(), lows.tolist(), closes.tolist()
        )
    ]


def _ct_tick_arrays(
    stamps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized CT (session_key, window_open, entries_allowed, no_trade) arrays."""
    sec = (stamps // 10_000_000).astype(np.int64)
    lo_s = int(sec[0])
    hi_s = int(sec[-1])
    if lo_s > hi_s:
        lo_s = int(np.min(sec))
        hi_s = int(np.max(sec))
    off0 = datetime.fromtimestamp(lo_s, UTC).astimezone(CT).utcoffset()
    off1 = datetime.fromtimestamp(hi_s, UTC).astimezone(CT).utcoffset()

    if off0 is not None and off0 == off1 and (hi_s - lo_s) < 30 * 86_400:
        off_s = int(off0.total_seconds())
        local_sec = sec + off_s
        minute = ((local_sec % 86_400) // 60).astype(np.int32)
        wd = (((local_sec // 86_400) + 3) % 7).astype(np.int8)
        # Day rolls at 17:00 CT (REOPEN_CT); local_sec is already CT-shifted.
        sess_day = (local_sec + _SESSION_ROLL_HOURS * 3600) // 86_400
        # Map the 1-2 unique session days to YYYYMMDD ints without allocating DatetimeIndex.
        d_min = int(np.min(sess_day))
        d_max = int(np.max(sess_day))
        if d_min == d_max:
            dt_d = date.fromordinal(d_min + 719163)
            sid_key = np.full(
                sec.size,
                dt_d.year * 10_000 + dt_d.month * 100 + dt_d.day,
                dtype=np.int32,
            )
        else:
            lut = np.empty(d_max - d_min + 1, dtype=np.int32)
            for k in range(lut.size):
                dt_d = date.fromordinal(d_min + k + 719163)
                lut[k] = dt_d.year * 10_000 + dt_d.month * 100 + dt_d.day
            sid_key = lut[sess_day - d_min]
    else:
        import pandas as pd

        idx = pd.to_datetime(stamps // 10, unit="us", utc=True).tz_convert(CT)
        minute = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int32)
        wd = idx.day_of_week.to_numpy(dtype=np.int8)
        shifted = idx + pd.Timedelta(hours=_SESSION_ROLL_HOURS)
        sid_key = (
            shifted.year.to_numpy(dtype=np.int32) * 10_000
            + shifted.month.to_numpy(dtype=np.int32) * 100
            + shifted.day.to_numpy(dtype=np.int32)
        )

    reopen_m = 17 * 60
    flatten_m = 15 * 60 + 5
    no_new_m = 14 * 60 + 50

    win_open = np.where(
        wd == 5,
        False,
        np.where(
            wd == 6,
            minute >= reopen_m,
            np.where(
                wd == 4,
                minute < flatten_m,
                ~((minute >= flatten_m) & (minute < reopen_m)),
            ),
        ),
    ).astype(np.int8)

    ent_ok = (~((minute >= no_new_m) & (minute < reopen_m))).astype(np.int8)

    nt = np.zeros(minute.size, dtype=np.int8)
    for s, e in DEFAULT_NO_TRADE:
        if s < e:
            nt |= ((minute >= s) & (minute < e)).astype(np.int8)
        else:
            nt |= ((minute >= s) | (minute < e)).astype(np.int8)

    return sid_key, win_open, ent_ok, nt


def _ct_bar_sid_wid(bar_t_ends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized CT (session_key, week_key) arrays for bar close timestamps."""
    import pandas as pd

    if bar_t_ends.size == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    idx = pd.to_datetime((bar_t_ends - 1) // 10, unit="us", utc=True).tz_convert(CT)
    shifted = idx + pd.Timedelta(hours=_SESSION_ROLL_HOURS)
    sid_key = (
        shifted.year.to_numpy(dtype=np.int32) * 10_000
        + shifted.month.to_numpy(dtype=np.int32) * 100
        + shifted.day.to_numpy(dtype=np.int32)
    )
    iso = shifted.isocalendar()
    wid_key = (
        iso.year.to_numpy(dtype=np.int32) * 100
        + iso.week.to_numpy(dtype=np.int32)
    )
    return sid_key, wid_key


if _HAS_NUMBA:

    @_njit(cache=True)
    def _rt_nb(price: float) -> float:
        return round(price / TICK_SIZE) * TICK_SIZE

    @_njit(cache=True)
    def _run_session_njit(
        # Tick arrays
        stamps,
        prices,
        tick_sid,
        tick_win_open,
        tick_ent_ok,
        tick_no_trade,
        dense,
        # Bar arrays
        bar_t_ends,
        bar_h,
        bar_l,
        bar_c,
        bar_sid,
        bar_wid,
        # Params
        grid_pts,
        tp_pts,
        max_lots,
        max_park_dist,
        arm_bars,
        stop_dollars,
        server_stop,
        daily_kill,
        soft_cap,
        hard_cap,
        bias_fast,
        bias_slow,
        bias_slope,
        bias_hold,
        follow_bias,
        reanchor_park,
        hl_cooldown,
        atr_max,
        pivot_left,
        pivot_right,
        pivot_cd,
        shorts_enabled,
        slip_ticks,
        seed_cd_100ns,
        park_cd_100ns,
        # Mutable indicator state arrays
        closes_buf,  # float64[2000]
        closes_len_arr,  # int64[1] (total appended up to 2000)
        closes_head_arr,  # int64[1]
        piv_h_buf,  # float64[piv_cap]
        piv_l_buf,  # float64[piv_cap]
        piv_len_arr,  # int64[1]
        piv_head_arr,  # int64[1]
        tr_buf,  # float64[ATR_LEN]
        tr_len_arr,  # int64[1]
        # Mutable lot arrays
        lot_entry,  # float64[lot_cap]
        lot_tp,  # float64[lot_cap]
        lot_dir,  # int64[lot_cap]
        # Packed float/int state
        fstate,  # float64[24]
        istate,  # int64[28]
    ):
        # Unpack fstate
        atr_prev_close = fstate[0]
        atr_val = fstate[1]
        piv_last_sh = fstate[2]
        piv_last_sl = fstate[3]
        piv_broken_sh = fstate[4]
        piv_broken_sl = fstate[5]
        ext_dh = fstate[6]
        ext_dl = fstate[7]
        ext_wh = fstate[8]
        ext_wl = fstate[9]
        sma_fast = fstate[10]
        sma_slow = fstate[11]
        ref_low = fstate[12]
        ref_high = fstate[13]
        park_price = fstate[14]
        realized = fstate[15]
        day_peak = fstate[16]
        day_start_equity = fstate[17]
        equity = fstate[18]
        camp_net = fstate[19]
        camp_comm = fstate[20]
        min_eq_today = fstate[21]
        max_dd_today = fstate[22]
        realized_dd_today = fstate[23]

        # Unpack istate
        piv_long_cd = istate[0]
        piv_short_cd = istate[1]
        ext_sid = istate[2]
        ext_wid = istate[3]
        ext_bars_since = istate[4]
        bias = istate[5]
        bias_cand = istate[6]
        bias_cand_n = istate[7]
        bars_since_low = istate[8]
        bars_since_high = istate[9]
        need_arm = istate[10]
        campaign_id_seq = istate[11]
        n_lots = istate[12]
        direction = istate[13]
        hl_lock = istate[14]
        halted = istate[15]
        soft_capped = istate[16]
        session_date = istate[17]
        camp_bias = istate[18]
        camp_seed_ts = istate[19]
        camp_tp = istate[20]
        camp_park = istate[21]
        camp_max_lots = istate[22]
        last_seed_ts = istate[23]
        last_park_place_ts = istate[24]
        ds_campaigns = istate[25]
        ds_lots_traded = istate[26]
        ds_wins = istate[27]
        ds_losses = istate[28]

        # Day stats accumulators for this session
        ds_net = 0.0
        ds_comm = 0.0
        ds_max_intraday_dd = 0.0
        ds_max_day_start_dd = 0.0
        ds_min_equity = 0.0

        closes_cap = closes_buf.shape[0]
        closes_len = closes_len_arr[0]
        closes_head = closes_head_arr[0]
        piv_cap = piv_h_buf.shape[0]
        piv_len = piv_len_arr[0]
        piv_head = piv_head_arr[0]
        tr_len = tr_len_arr[0]

        # Output buffers (auto-grown if needed)
        fill_cap = 256
        f_ts = np.empty(fill_cap, dtype=np.int64)
        f_kind = np.empty(fill_cap, dtype=np.int8)
        f_side = np.empty(fill_cap, dtype=np.int8)  # 1=buy, -1=sell
        f_price = np.empty(fill_cap, dtype=np.float64)
        f_lots_after = np.empty(fill_cap, dtype=np.int32)
        f_camp_id = np.empty(fill_cap, dtype=np.int32)
        f_pnl = np.empty(fill_cap, dtype=np.float64)
        f_comm = np.empty(fill_cap, dtype=np.float64)
        f_reason = np.empty(fill_cap, dtype=np.int8)
        n_fills = 0

        camp_cap = 64
        c_id = np.empty(camp_cap, dtype=np.int32)
        c_dir = np.empty(camp_cap, dtype=np.int8)
        c_bias = np.empty(camp_cap, dtype=np.int8)
        c_seed_ts = np.empty(camp_cap, dtype=np.int64)
        c_end_ts = np.empty(camp_cap, dtype=np.int64)
        c_reason = np.empty(camp_cap, dtype=np.int8)
        c_lots_max = np.empty(camp_cap, dtype=np.int32)
        c_net = np.empty(camp_cap, dtype=np.float64)
        c_comm = np.empty(camp_cap, dtype=np.float64)
        c_n_tp = np.empty(camp_cap, dtype=np.int32)
        c_n_park = np.empty(camp_cap, dtype=np.int32)
        n_camps = 0

        n_ticks = stamps.shape[0]
        n_bars = bar_t_ends.shape[0]
        bar_i = 0
        last_flat_sec = -1
        bias_need = bias_slow + bias_slope + 1
        piv_need = pivot_left + pivot_right + 1
        slip_pts = slip_ticks * TICK_SIZE

        for idx_pass in range(2):
            # idx_pass == 0: main tick loop with interleaved bar closes
            # idx_pass == 1: trailing bars after last tick
            n_iter = n_ticks if idx_pass == 0 else 1
            for i in range(n_iter):
                if idx_pass == 0:
                    ts = stamps[i]
                    bar_limit_ts = ts
                else:
                    ts = 0
                    bar_limit_ts = 9223372036854775807  # int64 max

                # Process all bars that closed <= current tick (or all remaining on pass 1)
                while bar_i < n_bars and bar_t_ends[bar_i] <= bar_limit_ts:
                    bh = bar_h[bar_i]
                    bl = bar_l[bar_i]
                    bc = bar_c[bar_i]
                    bsid = bar_sid[bar_i]
                    bwid = bar_wid[bar_i]
                    bar_i += 1

                    # 1. closes.append(bc)
                    if closes_len < closes_cap:
                        closes_buf[(closes_head + closes_len) % closes_cap] = bc
                        closes_len += 1
                    else:
                        closes_buf[closes_head] = bc
                        closes_head = (closes_head + 1) % closes_cap

                    # 2. atr.on_bar(bh, bl, bc)
                    if np.isnan(atr_prev_close):
                        tr = bh - bl
                    else:
                        d1 = bh - bl
                        d2 = abs(bh - atr_prev_close)
                        d3 = abs(bl - atr_prev_close)
                        tr = d1 if d1 >= d2 else d2
                        if d3 > tr:
                            tr = d3
                    atr_prev_close = bc
                    if np.isnan(atr_val):
                        tr_buf[tr_len] = tr
                        tr_len += 1
                        if tr_len >= ATR_LEN:
                            s_tr = 0.0
                            for k in range(tr_len):
                                s_tr += tr_buf[k]
                            atr_val = s_tr / ATR_LEN
                            tr_len = 0
                    else:
                        atr_val = (atr_val * (ATR_LEN - 1) + tr) / ATR_LEN

                    # 3. pivots.on_bar(bh, bl)
                    if piv_long_cd > 0:
                        piv_long_cd -= 1
                    if piv_short_cd > 0:
                        piv_short_cd -= 1
                    if piv_len < piv_cap:
                        pos = (piv_head + piv_len) % piv_cap
                        piv_h_buf[pos] = bh
                        piv_l_buf[pos] = bl
                        piv_len += 1
                    else:
                        piv_h_buf[piv_head] = bh
                        piv_l_buf[piv_head] = bl
                        piv_head = (piv_head + 1) % piv_cap
                    if piv_len >= piv_need:
                        cidx = piv_len - 1 - pivot_right
                        ph = piv_h_buf[(piv_head + cidx) % piv_cap]
                        pl = piv_l_buf[(piv_head + cidx) % piv_cap]
                        is_sh = True
                        for k in range(1, pivot_left + 1):
                            if not (ph > piv_h_buf[(piv_head + cidx - k) % piv_cap]):
                                is_sh = False
                                break
                        if is_sh:
                            for k in range(1, pivot_right + 1):
                                if not (ph > piv_h_buf[(piv_head + cidx + k) % piv_cap]):
                                    is_sh = False
                                    break
                        if is_sh:
                            if np.isnan(piv_last_sh) or piv_last_sh != ph:
                                piv_last_sh = ph
                                if not np.isnan(piv_broken_sh) and piv_broken_sh == ph:
                                    piv_broken_sh = np.nan

                        is_sl = True
                        for k in range(1, pivot_left + 1):
                            if not (pl < piv_l_buf[(piv_head + cidx - k) % piv_cap]):
                                is_sl = False
                                break
                        if is_sl:
                            for k in range(1, pivot_right + 1):
                                if not (pl < piv_l_buf[(piv_head + cidx + k) % piv_cap]):
                                    is_sl = False
                                    break
                        if is_sl:
                            if np.isnan(piv_last_sl) or piv_last_sl != pl:
                                piv_last_sl = pl
                                if not np.isnan(piv_broken_sl) and piv_broken_sl == pl:
                                    piv_broken_sl = np.nan

                    # 4. extremes.on_bar(dt, bh, bl)
                    hl_fired = False
                    if ext_sid != bsid:
                        ext_sid = bsid
                        ext_dh = bh
                        ext_dl = bl
                        ext_bars_since = 0
                    if ext_wid != bwid:
                        ext_wid = bwid
                        ext_wh = bh
                        ext_wl = bl
                        ext_bars_since = 0
                    if bh > ext_dh:
                        ext_dh = bh
                        ext_bars_since = 0
                        hl_fired = True
                    elif bl < ext_dl:
                        ext_dl = bl
                        ext_bars_since = 0
                        hl_fired = True
                    elif bh > ext_wh:
                        ext_wh = bh
                        ext_bars_since = 0
                        hl_fired = True
                    elif bl < ext_wl:
                        ext_wl = bl
                        ext_bars_since = 0
                        hl_fired = True
                    else:
                        ext_bars_since += 1
                    if hl_fired and n_lots > 0:
                        hl_lock = 1
                        park_price = np.nan

                    # 5. arm counters
                    if np.isnan(ref_low) or bl < ref_low:
                        ref_low = bl
                        bars_since_low = 0
                    else:
                        bars_since_low += 1
                    if np.isnan(ref_high) or bh > ref_high:
                        ref_high = bh
                        bars_since_high = 0
                    else:
                        bars_since_high += 1

                    # 6. _update_bias()
                    if closes_len < bias_need:
                        bias = _BIAS_NONE
                        sma_fast = np.nan
                        sma_slow = np.nan
                    else:
                        sf = 0.0
                        for k in range(closes_len - bias_fast, closes_len):
                            sf += closes_buf[(closes_head + k) % closes_cap]
                        sf /= bias_fast
                        sf_prev = 0.0
                        for k in range(closes_len - bias_fast - bias_slope, closes_len - bias_slope):
                            sf_prev += closes_buf[(closes_head + k) % closes_cap]
                        sf_prev /= bias_fast
                        ss = 0.0
                        for k in range(closes_len - bias_slow, closes_len):
                            ss += closes_buf[(closes_head + k) % closes_cap]
                        ss /= bias_slow
                        ss_prev = 0.0
                        for k in range(closes_len - bias_slow - bias_slope, closes_len - bias_slope):
                            ss_prev += closes_buf[(closes_head + k) % closes_cap]
                        ss_prev /= bias_slow

                        sma_fast = sf
                        sma_slow = ss
                        up_f = sf > sf_prev
                        up_s = ss > ss_prev
                        dn_f = sf < sf_prev
                        dn_s = ss < ss_prev
                        if up_f and up_s:
                            raw = _BIAS_UP
                        elif dn_f and dn_s:
                            raw = _BIAS_DOWN
                        else:
                            raw = _BIAS_MIXED
                        if bias == _BIAS_NONE:
                            bias = raw
                            bias_cand = raw
                            bias_cand_n = 0
                        elif raw == bias:
                            bias_cand = raw
                            bias_cand_n = 0
                        else:
                            bias_cand_n = bias_cand_n + 1 if raw == bias_cand else 1
                            bias_cand = raw
                            if bias_cand_n >= bias_hold:
                                bias = raw
                                bias_cand_n = 0

                if idx_pass == 1:
                    break

                # Dense flat skipping
                if dense and n_lots == 0:
                    sec = ts // 10_000_000
                    if i + 1 < n_ticks and (stamps[i + 1] // 10_000_000) == sec:
                        continue
                    if sec == last_flat_sec:
                        continue
                    last_flat_sec = sec

                price = prices[i]
                tsid = tick_sid[i]
                win_open = tick_win_open[i]
                ent_ok = tick_ent_ok[i]
                nt = tick_no_trade[i]

                # --- on_tick ---
                # _roll_day_risk
                if session_date != tsid:
                    if max_dd_today > ds_max_intraday_dd:
                        ds_max_intraday_dd = max_dd_today
                    if realized_dd_today > ds_max_day_start_dd:
                        ds_max_day_start_dd = realized_dd_today
                    if min_eq_today < ds_min_equity:
                        ds_min_equity = min_eq_today
                    session_date = tsid
                    realized = 0.0
                    day_peak = 0.0
                    day_start_equity = equity
                    halted = 0
                    soft_capped = 0
                    min_eq_today = 0.0
                    max_dd_today = 0.0
                    realized_dd_today = 0.0

                # _mark_equity
                open_pnl = 0.0
                for k in range(n_lots):
                    open_pnl += (price - lot_entry[k]) * lot_dir[k] * POINT_VALUE
                eq = equity + open_pnl
                if (eq - day_start_equity) < min_eq_today:
                    min_eq_today = eq - day_start_equity
                dd = day_peak - eq
                if dd > max_dd_today:
                    max_dd_today = dd
                rdd = day_start_equity - equity
                if rdd > realized_dd_today:
                    realized_dd_today = rdd

                # pivots.check_breakout
                if pivot_cd > 0:
                    if (
                        not np.isnan(piv_last_sh)
                        and price > piv_last_sh
                        and (np.isnan(piv_broken_sh) or piv_broken_sh != piv_last_sh)
                    ):
                        piv_long_cd = pivot_cd
                        piv_broken_sh = piv_last_sh
                    if (
                        not np.isnan(piv_last_sl)
                        and price < piv_last_sl
                        and (np.isnan(piv_broken_sl) or piv_broken_sl != piv_last_sl)
                    ):
                        piv_short_cd = pivot_cd
                        piv_broken_sl = piv_last_sl

                # extremes.live_break
                live_hit = False
                if not np.isnan(ext_dh) and price > ext_dh:
                    live_hit = True
                elif not np.isnan(ext_dl) and price < ext_dl:
                    live_hit = True
                elif not np.isnan(ext_wh) and price > ext_wh:
                    live_hit = True
                elif not np.isnan(ext_wl) and price < ext_wl:
                    live_hit = True
                if live_hit and n_lots > 0:
                    hl_lock = 1
                    park_price = np.nan

                # Helper macro-like inline flatten flag
                flatten_reason = -1  # -1 = none
                flatten_kind = -1
                do_halt_after = False

                if n_lots > 0 and win_open == 0:
                    flatten_reason = 5  # flatten_session
                    flatten_kind = 5  # flatten
                else:
                    total = realized + open_pnl
                    if total > day_peak:
                        day_peak = total

                    if halted == 0:
                        if total <= -daily_kill:
                            flatten_reason = 6  # daily_kill
                            flatten_kind = 6
                            do_halt_after = True
                        elif total >= hard_cap:
                            flatten_reason = 7  # hard_cap
                            flatten_kind = 7
                            do_halt_after = True
                        elif total >= soft_cap:
                            soft_capped = 1
                            park_price = np.nan

                    if flatten_reason == -1 and n_lots > 0 and open_pnl <= -stop_dollars:
                        flatten_reason = 3  # stop
                        flatten_kind = 3

                    if flatten_reason == -1 and n_lots > 0 and server_stop > 0.0:
                        s_ent = 0.0
                        for k in range(n_lots):
                            s_ent += lot_entry[k]
                        avg = s_ent / n_lots
                        stop_dist = server_stop / (POINT_VALUE * n_lots)
                        if (direction > 0 and price <= avg - stop_dist) or (
                            direction < 0 and price >= avg + stop_dist
                        ):
                            flatten_reason = 4  # server_stop
                            flatten_kind = 4

                if flatten_reason != -1:
                    # Close all lots in FIFO order (market/stop fill: apply adverse slippage)
                    rem_lots = n_lots
                    for k in range(n_lots):
                        fill_price = _rt_nb(price - lot_dir[k] * slip_pts)
                        pnl = (fill_price - lot_entry[k]) * lot_dir[k] * POINT_VALUE
                        comm = COMMISSION_PER_SIDE
                        net = pnl - comm
                        realized += net
                        equity += net
                        camp_net += net
                        camp_comm += comm
                        ds_net += net
                        ds_comm += comm
                        if realized > day_peak:
                            day_peak = realized
                        rem_lots -= 1
                        if n_fills >= fill_cap:
                            new_cap = fill_cap * 2
                            f_ts = np.concatenate((f_ts, np.empty(fill_cap, dtype=np.int64)))
                            f_kind = np.concatenate((f_kind, np.empty(fill_cap, dtype=np.int8)))
                            f_side = np.concatenate((f_side, np.empty(fill_cap, dtype=np.int8)))
                            f_price = np.concatenate((f_price, np.empty(fill_cap, dtype=np.float64)))
                            f_lots_after = np.concatenate((f_lots_after, np.empty(fill_cap, dtype=np.int32)))
                            f_camp_id = np.concatenate((f_camp_id, np.empty(fill_cap, dtype=np.int32)))
                            f_pnl = np.concatenate((f_pnl, np.empty(fill_cap, dtype=np.float64)))
                            f_comm = np.concatenate((f_comm, np.empty(fill_cap, dtype=np.float64)))
                            f_reason = np.concatenate((f_reason, np.empty(fill_cap, dtype=np.int8)))
                            fill_cap = new_cap
                        f_ts[n_fills] = ts
                        f_kind[n_fills] = flatten_kind
                        f_side[n_fills] = -1 if lot_dir[k] > 0 else 1
                        f_price[n_fills] = fill_price
                        f_lots_after[n_fills] = rem_lots
                        f_camp_id[n_fills] = campaign_id_seq
                        f_pnl[n_fills] = pnl
                        f_comm[n_fills] = comm
                        f_reason[n_fills] = flatten_reason
                        n_fills += 1
                        ds_lots_traded += 1
                        if net > 0.0:
                            ds_wins += 1
                        elif net < 0.0:
                            ds_losses += 1
                    n_lots = 0
                    # _end_campaign
                    if campaign_id_seq > 0 or camp_seed_ts != 0:
                        if n_camps >= camp_cap:
                            new_cap = camp_cap * 2
                            c_id = np.concatenate((c_id, np.empty(camp_cap, dtype=np.int32)))
                            c_dir = np.concatenate((c_dir, np.empty(camp_cap, dtype=np.int8)))
                            c_bias = np.concatenate((c_bias, np.empty(camp_cap, dtype=np.int8)))
                            c_seed_ts = np.concatenate((c_seed_ts, np.empty(camp_cap, dtype=np.int64)))
                            c_end_ts = np.concatenate((c_end_ts, np.empty(camp_cap, dtype=np.int64)))
                            c_reason = np.concatenate((c_reason, np.empty(camp_cap, dtype=np.int8)))
                            c_lots_max = np.concatenate((c_lots_max, np.empty(camp_cap, dtype=np.int32)))
                            c_net = np.concatenate((c_net, np.empty(camp_cap, dtype=np.float64)))
                            c_comm = np.concatenate((c_comm, np.empty(camp_cap, dtype=np.float64)))
                            c_n_tp = np.concatenate((c_n_tp, np.empty(camp_cap, dtype=np.int32)))
                            c_n_park = np.concatenate((c_n_park, np.empty(camp_cap, dtype=np.int32)))
                            camp_cap = new_cap
                        c_id[n_camps] = campaign_id_seq
                        c_dir[n_camps] = 1 if direction > 0 else -1
                        c_bias[n_camps] = camp_bias
                        c_seed_ts[n_camps] = camp_seed_ts
                        c_end_ts[n_camps] = ts
                        c_reason[n_camps] = flatten_reason
                        c_lots_max[n_camps] = camp_max_lots
                        c_net[n_camps] = camp_net
                        c_comm[n_camps] = camp_comm
                        c_n_tp[n_camps] = camp_tp
                        c_n_park[n_camps] = camp_park
                        n_camps += 1
                        ds_campaigns += 1
                        park_price = np.nan
                        hl_lock = 0
                        camp_seed_ts = 0
                        camp_net = 0.0
                        camp_comm = 0.0
                        camp_tp = 0
                        camp_park = 0
                        camp_max_lots = 0
                        if flatten_reason == 3 or flatten_reason == 4:
                            need_arm = 1
                            ref_low = np.nan
                            ref_high = np.nan
                            bars_since_low = 0
                            bars_since_high = 0
                    if do_halt_after:
                        halted = 1
                    continue

                # Take-profits (resting limit touch — unslipped)
                if n_lots > 0:
                    w_idx = 0
                    cur_count = n_lots
                    for k in range(n_lots):
                        le = lot_entry[k]
                        lt = lot_tp[k]
                        ld = lot_dir[k]
                        hit = (price >= lt) if ld > 0 else (price <= lt)
                        if hit:
                            pnl = (lt - le) * ld * POINT_VALUE
                            comm = COMMISSION_PER_SIDE
                            net = pnl - comm
                            realized += net
                            equity += net
                            camp_net += net
                            camp_comm += comm
                            ds_net += net
                            ds_comm += comm
                            if realized > day_peak:
                                day_peak = realized
                            cur_count -= 1
                            if n_fills >= fill_cap:
                                new_cap = fill_cap * 2
                                f_ts = np.concatenate((f_ts, np.empty(fill_cap, dtype=np.int64)))
                                f_kind = np.concatenate((f_kind, np.empty(fill_cap, dtype=np.int8)))
                                f_side = np.concatenate((f_side, np.empty(fill_cap, dtype=np.int8)))
                                f_price = np.concatenate((f_price, np.empty(fill_cap, dtype=np.float64)))
                                f_lots_after = np.concatenate((f_lots_after, np.empty(fill_cap, dtype=np.int32)))
                                f_camp_id = np.concatenate((f_camp_id, np.empty(fill_cap, dtype=np.int32)))
                                f_pnl = np.concatenate((f_pnl, np.empty(fill_cap, dtype=np.float64)))
                                f_comm = np.concatenate((f_comm, np.empty(fill_cap, dtype=np.float64)))
                                f_reason = np.concatenate((f_reason, np.empty(fill_cap, dtype=np.int8)))
                                fill_cap = new_cap
                            f_ts[n_fills] = ts
                            f_kind[n_fills] = 2  # tp
                            f_side[n_fills] = -1 if ld > 0 else 1
                            f_price[n_fills] = lt
                            f_lots_after[n_fills] = cur_count
                            f_camp_id[n_fills] = campaign_id_seq
                            f_pnl[n_fills] = pnl
                            f_comm[n_fills] = comm
                            f_reason[n_fills] = 2  # tp
                            n_fills += 1
                            ds_lots_traded += 1
                            if net > 0.0:
                                ds_wins += 1
                            elif net < 0.0:
                                ds_losses += 1
                            camp_tp += 1
                        else:
                            lot_entry[w_idx] = le
                            lot_tp[w_idx] = lt
                            lot_dir[w_idx] = ld
                            w_idx += 1
                    n_lots = w_idx
                    if n_lots == 0:
                        # _end_campaign(ts, "tp_flat")
                        if n_camps >= camp_cap:
                            new_cap = camp_cap * 2
                            c_id = np.concatenate((c_id, np.empty(camp_cap, dtype=np.int32)))
                            c_dir = np.concatenate((c_dir, np.empty(camp_cap, dtype=np.int8)))
                            c_bias = np.concatenate((c_bias, np.empty(camp_cap, dtype=np.int8)))
                            c_seed_ts = np.concatenate((c_seed_ts, np.empty(camp_cap, dtype=np.int64)))
                            c_end_ts = np.concatenate((c_end_ts, np.empty(camp_cap, dtype=np.int64)))
                            c_reason = np.concatenate((c_reason, np.empty(camp_cap, dtype=np.int8)))
                            c_lots_max = np.concatenate((c_lots_max, np.empty(camp_cap, dtype=np.int32)))
                            c_net = np.concatenate((c_net, np.empty(camp_cap, dtype=np.float64)))
                            c_comm = np.concatenate((c_comm, np.empty(camp_cap, dtype=np.float64)))
                            c_n_tp = np.concatenate((c_n_tp, np.empty(camp_cap, dtype=np.int32)))
                            c_n_park = np.concatenate((c_n_park, np.empty(camp_cap, dtype=np.int32)))
                            camp_cap = new_cap
                        c_id[n_camps] = campaign_id_seq
                        c_dir[n_camps] = 1 if direction > 0 else -1
                        c_bias[n_camps] = camp_bias
                        c_seed_ts[n_camps] = camp_seed_ts
                        c_end_ts[n_camps] = ts
                        c_reason[n_camps] = 8  # tp_flat
                        c_lots_max[n_camps] = camp_max_lots
                        c_net[n_camps] = camp_net
                        c_comm[n_camps] = camp_comm
                        c_n_tp[n_camps] = camp_tp
                        c_n_park[n_camps] = camp_park
                        n_camps += 1
                        ds_campaigns += 1
                        park_price = np.nan
                        hl_lock = 0
                        camp_seed_ts = 0
                        camp_net = 0.0
                        camp_comm = 0.0
                        camp_tp = 0
                        camp_park = 0
                        camp_max_lots = 0
                        continue

                    if reanchor_park != 0 and not np.isnan(park_price):
                        spacing = grid_pts / 4.0 if (n_lots % 3 == 0) else grid_pts / 2.0
                        if direction > 0:
                            ext_e = lot_entry[0]
                            for k in range(1, n_lots):
                                if lot_entry[k] < ext_e:
                                    ext_e = lot_entry[k]
                            px = ext_e - spacing
                        else:
                            ext_e = lot_entry[0]
                            for k in range(1, n_lots):
                                if lot_entry[k] > ext_e:
                                    ext_e = lot_entry[k]
                            px = ext_e + spacing
                        if max_park_dist > 0.0 and direction * (price - px) > max_park_dist:
                            px = price - direction * grid_pts
                        px = _rt_nb(px)
                        for _ in range(2):
                            if direction * (price - px) > TICK_SIZE:
                                break
                            px = _rt_nb(px - direction * grid_pts / 2.0)
                        if direction * (price - px) > TICK_SIZE:
                            park_price = px

                # Park fill (resting limit touch — unslipped)
                if (
                    n_lots > 0
                    and not np.isnan(park_price)
                    and hl_lock == 0
                    and soft_capped == 0
                    and halted == 0
                ):
                    filled = (price <= park_price) if direction > 0 else (price >= park_price)
                    if filled and n_lots < max_lots:
                        entry = _rt_nb(park_price)
                        tp = _rt_nb(entry + direction * tp_pts)
                        lot_entry[n_lots] = entry
                        lot_tp[n_lots] = tp
                        lot_dir[n_lots] = direction
                        n_lots += 1
                        if n_lots > camp_max_lots:
                            camp_max_lots = n_lots
                        camp_park += 1
                        park_price = np.nan
                        comm = COMMISSION_PER_SIDE
                        realized -= comm
                        equity -= comm
                        camp_net -= comm
                        camp_comm += comm
                        ds_net -= comm
                        ds_comm += comm
                        if realized > day_peak:
                            day_peak = realized
                        if n_fills >= fill_cap:
                            new_cap = fill_cap * 2
                            f_ts = np.concatenate((f_ts, np.empty(fill_cap, dtype=np.int64)))
                            f_kind = np.concatenate((f_kind, np.empty(fill_cap, dtype=np.int8)))
                            f_side = np.concatenate((f_side, np.empty(fill_cap, dtype=np.int8)))
                            f_price = np.concatenate((f_price, np.empty(fill_cap, dtype=np.float64)))
                            f_lots_after = np.concatenate((f_lots_after, np.empty(fill_cap, dtype=np.int32)))
                            f_camp_id = np.concatenate((f_camp_id, np.empty(fill_cap, dtype=np.int32)))
                            f_pnl = np.concatenate((f_pnl, np.empty(fill_cap, dtype=np.float64)))
                            f_comm = np.concatenate((f_comm, np.empty(fill_cap, dtype=np.float64)))
                            f_reason = np.concatenate((f_reason, np.empty(fill_cap, dtype=np.int8)))
                            fill_cap = new_cap
                        f_ts[n_fills] = ts
                        f_kind[n_fills] = 1  # park
                        f_side[n_fills] = 1 if direction > 0 else -1
                        f_price[n_fills] = entry
                        f_lots_after[n_fills] = n_lots
                        f_camp_id[n_fills] = campaign_id_seq
                        f_pnl[n_fills] = 0.0
                        f_comm[n_fills] = comm
                        f_reason[n_fills] = 1  # park
                        n_fills += 1

                # Cancel park if bias flipped
                if n_lots > 0 and follow_bias != 0:
                    need_b = _BIAS_UP if direction > 0 else _BIAS_DOWN
                    if bias != need_b:
                        park_price = np.nan

                # Place / refresh park
                if (
                    n_lots > 0
                    and np.isnan(park_price)
                    and hl_lock == 0
                    and soft_capped == 0
                    and halted == 0
                    and nt == 0
                    and ent_ok != 0
                    and win_open != 0
                    and n_lots < max_lots
                ):
                    if follow_bias != 0:
                        need_b = _BIAS_UP if direction > 0 else _BIAS_DOWN
                        if bias != need_b:
                            continue
                    if ts - last_park_place_ts >= park_cd_100ns:
                        spacing = grid_pts / 4.0 if (n_lots % 3 == 0) else grid_pts / 2.0
                        if direction > 0:
                            ext_e = lot_entry[0]
                            for k in range(1, n_lots):
                                if lot_entry[k] < ext_e:
                                    ext_e = lot_entry[k]
                            px = ext_e - spacing
                        else:
                            ext_e = lot_entry[0]
                            for k in range(1, n_lots):
                                if lot_entry[k] > ext_e:
                                    ext_e = lot_entry[k]
                            px = ext_e + spacing
                        if max_park_dist > 0.0 and direction * (price - px) > max_park_dist:
                            px = price - direction * grid_pts
                        px = _rt_nb(px)
                        for _ in range(2):
                            if direction * (price - px) > TICK_SIZE:
                                break
                            px = _rt_nb(px - direction * grid_pts / 2.0)
                        if direction * (price - px) > TICK_SIZE:
                            park_price = px
                            last_park_place_ts = ts

                # Seed new campaign
                if n_lots > 0 or halted != 0 or soft_capped != 0:
                    continue
                if win_open == 0 or ent_ok == 0 or nt != 0:
                    continue
                if hl_cooldown > 0 and ext_bars_since < hl_cooldown:
                    continue
                if atr_max > 0.0 and (np.isnan(atr_val) or atr_val > atr_max):
                    continue
                if follow_bias == 0:
                    want = 1
                elif bias == _BIAS_UP:
                    want = 1
                elif bias == _BIAS_DOWN and shorts_enabled != 0:
                    want = -1
                else:
                    continue
                if (want > 0 and piv_long_cd > 0) or (want < 0 and piv_short_cd > 0):
                    continue
                if need_arm != 0:
                    quiet = bars_since_high if want < 0 else bars_since_low
                    if quiet < arm_bars:
                        continue
                if ts - last_seed_ts < seed_cd_100ns:
                    continue

                # _seed(price, ts, want) — market entry applies adverse slippage
                last_seed_ts = ts
                campaign_id_seq += 1
                direction = want
                camp_bias = bias if bias != _BIAS_NONE else -1
                camp_seed_ts = ts
                camp_net = 0.0
                camp_comm = 0.0
                camp_tp = 0
                camp_park = 0
                entry = _rt_nb(price + want * slip_pts)
                tp = _rt_nb(entry + want * tp_pts)
                lot_entry[0] = entry
                lot_tp[0] = tp
                lot_dir[0] = want
                n_lots = 1
                camp_max_lots = 1
                park_price = np.nan
                hl_lock = 0
                need_arm = 0
                comm = COMMISSION_PER_SIDE
                realized -= comm
                equity -= comm
                camp_net -= comm
                camp_comm += comm
                ds_net -= comm
                ds_comm += comm
                if realized > day_peak:
                    day_peak = realized
                if n_fills >= fill_cap:
                    new_cap = fill_cap * 2
                    f_ts = np.concatenate((f_ts, np.empty(fill_cap, dtype=np.int64)))
                    f_kind = np.concatenate((f_kind, np.empty(fill_cap, dtype=np.int8)))
                    f_side = np.concatenate((f_side, np.empty(fill_cap, dtype=np.int8)))
                    f_price = np.concatenate((f_price, np.empty(fill_cap, dtype=np.float64)))
                    f_lots_after = np.concatenate((f_lots_after, np.empty(fill_cap, dtype=np.int32)))
                    f_camp_id = np.concatenate((f_camp_id, np.empty(fill_cap, dtype=np.int32)))
                    f_pnl = np.concatenate((f_pnl, np.empty(fill_cap, dtype=np.float64)))
                    f_comm = np.concatenate((f_comm, np.empty(fill_cap, dtype=np.float64)))
                    f_reason = np.concatenate((f_reason, np.empty(fill_cap, dtype=np.int8)))
                    fill_cap = new_cap
                f_ts[n_fills] = ts
                f_kind[n_fills] = 0  # seed
                f_side[n_fills] = 1 if want > 0 else -1
                f_price[n_fills] = entry
                f_lots_after[n_fills] = 1
                f_camp_id[n_fills] = campaign_id_seq
                f_pnl[n_fills] = 0.0
                f_comm[n_fills] = comm
                f_reason[n_fills] = 0  # seed
                n_fills += 1

        # Final session day stats peak update
        if max_dd_today > ds_max_intraday_dd:
            ds_max_intraday_dd = max_dd_today
        if realized_dd_today > ds_max_day_start_dd:
            ds_max_day_start_dd = realized_dd_today
        if min_eq_today < ds_min_equity:
            ds_min_equity = min_eq_today

        # Pack state back
        fstate[0] = atr_prev_close
        fstate[1] = atr_val
        fstate[2] = piv_last_sh
        fstate[3] = piv_last_sl
        fstate[4] = piv_broken_sh
        fstate[5] = piv_broken_sl
        fstate[6] = ext_dh
        fstate[7] = ext_dl
        fstate[8] = ext_wh
        fstate[9] = ext_wl
        fstate[10] = sma_fast
        fstate[11] = sma_slow
        fstate[12] = ref_low
        fstate[13] = ref_high
        fstate[14] = park_price
        fstate[15] = realized
        fstate[16] = day_peak
        fstate[17] = day_start_equity
        fstate[18] = equity
        fstate[19] = camp_net
        fstate[20] = camp_comm
        fstate[21] = min_eq_today
        fstate[22] = max_dd_today
        fstate[23] = realized_dd_today

        istate[0] = piv_long_cd
        istate[1] = piv_short_cd
        istate[2] = ext_sid
        istate[3] = ext_wid
        istate[4] = ext_bars_since
        istate[5] = bias
        istate[6] = bias_cand
        istate[7] = bias_cand_n
        istate[8] = bars_since_low
        istate[9] = bars_since_high
        istate[10] = need_arm
        istate[11] = campaign_id_seq
        istate[12] = n_lots
        istate[13] = direction
        istate[14] = hl_lock
        istate[15] = halted
        istate[16] = soft_capped
        istate[17] = session_date
        istate[18] = camp_bias
        istate[19] = camp_seed_ts
        istate[20] = camp_tp
        istate[21] = camp_park
        istate[22] = camp_max_lots
        istate[23] = last_seed_ts
        istate[24] = last_park_place_ts
        istate[25] = ds_campaigns
        istate[26] = ds_lots_traded
        istate[27] = ds_wins
        istate[28] = ds_losses

        closes_len_arr[0] = closes_len
        closes_head_arr[0] = closes_head
        piv_len_arr[0] = piv_len
        piv_head_arr[0] = piv_head
        tr_len_arr[0] = tr_len

        return (
            f_ts[:n_fills],
            f_kind[:n_fills],
            f_side[:n_fills],
            f_price[:n_fills],
            f_lots_after[:n_fills],
            f_camp_id[:n_fills],
            f_pnl[:n_fills],
            f_comm[:n_fills],
            f_reason[:n_fills],
            c_id[:n_camps],
            c_dir[:n_camps],
            c_bias[:n_camps],
            c_seed_ts[:n_camps],
            c_end_ts[:n_camps],
            c_reason[:n_camps],
            c_lots_max[:n_camps],
            c_net[:n_camps],
            c_comm[:n_camps],
            c_n_tp[:n_camps],
            c_n_park[:n_camps],
            ds_net,
            ds_comm,
            ds_max_intraday_dd,
            ds_max_day_start_dd,
            ds_min_equity,
        )


class AtrTracker:
    def __init__(self, n: int = ATR_LEN):
        self.n = n
        self.prev_close: Optional[float] = None
        self.atr: Optional[float] = None
        self._tr_buf: List[float] = []

    def on_bar(self, h: float, l: float, c: float) -> None:
        if self.prev_close is None:
            tr = h - l
        else:
            tr = max(h - l, abs(h - self.prev_close), abs(l - self.prev_close))
        self.prev_close = c
        if self.atr is None:
            self._tr_buf.append(tr)
            if len(self._tr_buf) >= self.n:
                self.atr = sum(self._tr_buf) / self.n
                self._tr_buf.clear()
        else:
            self.atr = (self.atr * (self.n - 1) + tr) / self.n


class PivotTracker:
    def __init__(self, left: int, right: int):
        self.left = max(1, left)
        self.right = max(1, right)
        self.bars: Deque[Tuple[float, float]] = deque(maxlen=self.left + self.right + 40)
        self.last_sh: Optional[float] = None
        self.last_sl: Optional[float] = None
        self.broken_sh: Optional[float] = None
        self.broken_sl: Optional[float] = None
        self.long_cd = 0
        self.short_cd = 0

    def on_bar(self, h: float, l: float) -> None:
        if self.long_cd > 0:
            self.long_cd -= 1
        if self.short_cd > 0:
            self.short_cd -= 1
        self.bars.append((h, l))
        need = self.left + self.right + 1
        if len(self.bars) < need:
            return
        idx = len(self.bars) - 1 - self.right
        ph, pl = self.bars[idx]
        if all(ph > self.bars[idx - i][0] for i in range(1, self.left + 1)) and all(
            ph > self.bars[idx + i][0] for i in range(1, self.right + 1)
        ):
            if self.last_sh != ph:
                self.last_sh = ph
                if self.broken_sh == ph:
                    self.broken_sh = None
        if all(pl < self.bars[idx - i][1] for i in range(1, self.left + 1)) and all(
            pl < self.bars[idx + i][1] for i in range(1, self.right + 1)
        ):
            if self.last_sl != pl:
                self.last_sl = pl
                if self.broken_sl == pl:
                    self.broken_sl = None

    def check_breakout(self, price: float, cd_len: int) -> None:
        if cd_len <= 0:
            return
        if self.last_sh is not None and price > self.last_sh and self.broken_sh != self.last_sh:
            self.long_cd = cd_len
            self.broken_sh = self.last_sh
        if self.last_sl is not None and price < self.last_sl and self.broken_sl != self.last_sl:
            self.short_cd = cd_len
            self.broken_sl = self.last_sl

    def blocks(self, direction: int) -> bool:
        if direction > 0 and self.long_cd > 0:
            return True
        if direction < 0 and self.short_cd > 0:
            return True
        return False


class ExtremeTracker:
    def __init__(self):
        self.sid = None
        self.wid = None
        self.dh = self.dl = self.wh = self.wl = None
        self.bars_since = 10**9
        self.events: List[str] = []

    def on_bar(self, dt: datetime, h: float, l: float) -> List[str]:
        sid, wid = session_day_id(dt), week_id(dt)
        fired: List[str] = []
        if self.sid != sid:
            self.sid, self.dh, self.dl = sid, h, l
            fired.append("session_roll")
            self.bars_since = 0
        if self.wid != wid:
            self.wid, self.wh, self.wl = wid, h, l
            fired.append("week_roll")
            self.bars_since = 0
        assert self.dh is not None and self.dl is not None
        assert self.wh is not None and self.wl is not None
        if h > self.dh:
            self.dh, self.bars_since = h, 0
            fired.append("DH")
        elif l < self.dl:
            self.dl, self.bars_since = l, 0
            fired.append("DL")
        elif h > self.wh:
            self.wh, self.bars_since = h, 0
            fired.append("WH")
        elif l < self.wl:
            self.wl, self.bars_since = l, 0
            fired.append("WL")
        else:
            self.bars_since += 1
        return fired

    def live_break(self, price: float) -> Optional[str]:
        if self.dh is not None and price > self.dh:
            return "DH"
        if self.dl is not None and price < self.dl:
            return "DL"
        if self.wh is not None and price > self.wh:
            return "WH"
        if self.wl is not None and price < self.wl:
            return "WL"
        return None


@dataclass
class EngineState:
    closes: Deque[float] = field(default_factory=lambda: deque(maxlen=2000))
    atr: AtrTracker = field(default_factory=AtrTracker)
    pivots: Optional[PivotTracker] = None
    extremes: ExtremeTracker = field(default_factory=ExtremeTracker)
    bias: Optional[str] = None
    sma_fast: Optional[float] = None
    sma_slow: Optional[float] = None
    _bias_cand: Optional[str] = None
    _bias_cand_n: int = 0
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    bars_since_low: int = 0
    bars_since_high: int = 0
    need_arm: bool = True
    campaign_id_seq: int = 0


def _date_to_key(d: Optional[date]) -> int:
    if d is None:
        return -1
    return d.year * 10_000 + d.month * 100 + d.day


def _key_to_date(k: int) -> Optional[date]:
    if k < 0:
        return None
    y, rem = divmod(int(k), 10_000)
    m, d = divmod(rem, 100)
    return date(y, m, d)


def _wid_to_key(w: Optional[Tuple[int, int]]) -> int:
    if w is None:
        return -1
    return int(w[0]) * 100 + int(w[1])


def _key_to_wid(k: int) -> Optional[Tuple[int, int]]:
    if k < 0:
        return None
    y, w = divmod(int(k), 100)
    return (y, w)


class SwingArmEngine:
    """Stateful simulator; call feed_session() per day file in chronological order."""

    def __init__(self, params: SwingArmParams, *, use_numba: bool = True):
        self.p = params
        self.use_numba = bool(use_numba and _HAS_NUMBA)
        self.state = EngineState(pivots=PivotTracker(params.pivot_left, params.pivot_right))
        self.lots: List[Lot] = []
        self.direction = 1
        self.park_price: Optional[float] = None
        self.hl_lock = False
        self.halted = False
        self.soft_capped = False
        self.realized = 0.0
        self.day_peak = 0.0
        self.day_start_equity = 0.0
        self.equity = 0.0  # realized only (cash)
        self.session_date = None
        self._session_ord = -1
        self.camp_bias = "n/a"
        self.camp_seed_ts = 0
        self.camp_net = 0.0
        self.camp_comm = 0.0
        self.camp_tp = 0
        self.camp_park = 0
        self.camp_max_lots = 0
        self.cur_day = ""
        self.fills: List[FillRow] = []
        self.campaigns: List[CampaignRow] = []
        self.day_stats: Dict[str, DayStats] = {}
        self._min_eq_today = 0.0
        self._max_dd_today = 0.0
        self._realized_dd_today = 0.0
        self._last_seed_ts = 0
        self._last_park_place_ts = 0
        self._seed_cooldown_100ns = 3 * 10_000_000
        self._park_cooldown_100ns = 5 * 10_000_000

    def _ds(self) -> DayStats:
        if self.cur_day not in self.day_stats:
            self.day_stats[self.cur_day] = DayStats(day=self.cur_day)
        return self.day_stats[self.cur_day]

    def _open_pnl(self, price: float) -> float:
        return sum((price - lot.entry) * lot.direction * POINT_VALUE for lot in self.lots)

    def _mark_equity(self, price: float) -> None:
        eq = self.equity + self._open_pnl(price)
        self._min_eq_today = min(self._min_eq_today, eq - self.day_start_equity)
        dd = self.day_peak - eq
        if dd > self._max_dd_today:
            self._max_dd_today = dd
        # realized-only day-start DD
        rdd = self.day_start_equity - self.equity
        if rdd > self._realized_dd_today:
            self._realized_dd_today = rdd

    def _roll_day_risk_ord(self, sid_ord: int) -> None:
        if self.session_date is not None and self.session_date.toordinal() == sid_ord:
            return
        # close prior day stats peaks
        if self.cur_day:
            ds = self._ds()
            ds.max_intraday_dd = max(ds.max_intraday_dd, self._max_dd_today)
            ds.max_day_start_dd = max(ds.max_day_start_dd, self._realized_dd_today)
            ds.min_equity = min(ds.min_equity, self._min_eq_today)
        self.session_date = date.fromordinal(sid_ord)
        self._session_ord = sid_ord
        self.realized = 0.0
        self.day_peak = 0.0
        self.day_start_equity = self.equity
        self.halted = False
        self.soft_capped = False
        self._min_eq_today = 0.0
        self._max_dd_today = 0.0
        self._realized_dd_today = 0.0

    def _roll_day_risk(self, dt: datetime) -> None:
        self._roll_day_risk_ord(session_day_id(dt).toordinal())

    def _update_bias(self) -> None:
        p = self.p
        f, sl, k = p.bias_fast, p.bias_slow, p.bias_slope
        need = sl + k + 1
        closes = self.state.closes
        n_closes = len(closes)
        if n_closes < need:
            self.state.bias = None
            self.state.sma_fast = self.state.sma_slow = None
            return

        # Only materialize the tail needed for slow+slope instead of copying all 2000 elements.
        tail = [closes[i] for i in range(n_closes - need, n_closes)]
        m = len(tail)
        sma_f = sum(tail[m - f : m]) / f
        sma_s = sum(tail[m - sl : m]) / sl
        sma_f_prev = sum(tail[m - f - k : m - k]) / f
        sma_s_prev = sum(tail[m - sl - k : m - k]) / sl
        self.state.sma_fast, self.state.sma_slow = sma_f, sma_s
        up_f, up_s = sma_f > sma_f_prev, sma_s > sma_s_prev
        dn_f, dn_s = sma_f < sma_f_prev, sma_s < sma_s_prev
        raw = "UP" if (up_f and up_s) else "DOWN" if (dn_f and dn_s) else "MIXED"
        if self.state.bias is None:
            self.state.bias = raw
            self.state._bias_cand, self.state._bias_cand_n = raw, 0
            return
        if raw == self.state.bias:
            self.state._bias_cand, self.state._bias_cand_n = raw, 0
        else:
            self.state._bias_cand_n = (
                self.state._bias_cand_n + 1 if raw == self.state._bias_cand else 1
            )
            self.state._bias_cand = raw
            if self.state._bias_cand_n >= p.bias_hold:
                self.state.bias = raw
                self.state._bias_cand_n = 0

    def _want_dir(self) -> int:
        if not self.p.follow_bias:
            return 1
        if self.state.bias == "UP":
            return 1
        if self.state.bias == "DOWN" and self.p.shorts_enabled:
            return -1
        return 0

    def _is_armed(self, d: int) -> bool:
        quiet = self.state.bars_since_high if d < 0 else self.state.bars_since_low
        return quiet >= self.p.arm_bars

    def _atr_blocks(self) -> bool:
        if self.p.atr_max <= 0:
            return False
        a = self.state.atr.atr
        return a is None or a > self.p.atr_max

    def _hl_blocks_seed(self) -> bool:
        if self.p.hl_cooldown <= 0:
            return False
        return self.state.extremes.bars_since < self.p.hl_cooldown

    def _next_park_price(self, price: float) -> Optional[float]:
        n = len(self.lots)
        if n == 0:
            return None
        spacing = self.p.grid_pts / 4 if n % 3 == 0 else self.p.grid_pts / 2
        d = self.direction
        if d > 0:
            px = min(lot.entry for lot in self.lots) - spacing
        else:
            px = max(lot.entry for lot in self.lots) + spacing
        if self.p.max_park_dist > 0 and d * (price - px) > self.p.max_park_dist:
            px = price - d * self.p.grid_pts
        px = rt(px)
        for _ in range(2):
            if d * (price - px) > TICK_SIZE:
                break
            px = rt(px - d * self.p.grid_pts / 2)
        return px if d * (price - px) > TICK_SIZE else None

    def _record_fill(
        self,
        ts: int,
        kind: str,
        side: str,
        price: float,
        pnl: float = 0.0,
        commission: float = 0.0,
        reason: str = "",
    ) -> None:
        self.fills.append(
            FillRow(
                day=self.cur_day,
                ts_100ns=ts,
                kind=kind,
                side=side,
                price=price,
                lots_after=len(self.lots),
                campaign_id=self.state.campaign_id_seq,
                pnl_dollars=pnl,
                commission=commission,
                reason=reason,
            )
        )

    def _book_realized(self, pnl: float, commission: float) -> None:
        net = pnl - commission
        self.realized += net
        self.equity += net
        self.camp_net += net
        self.camp_comm += commission
        ds = self._ds()
        ds.net_dollars += net
        ds.commission += commission
        total = self.realized  # open handled separately for caps
        self.day_peak = max(self.day_peak, total)

    def _close_lot(self, lot: Lot, price: float, ts: int, kind: str, reason: str) -> None:
        pnl = (price - lot.entry) * lot.direction * POINT_VALUE
        commission = COMMISSION_PER_SIDE  # exit side (entry already charged)
        # Entry commission was charged at open; exit here.
        self._book_realized(pnl, commission)
        side = "sell" if lot.direction > 0 else "buy"
        self.lots.remove(lot)
        self._record_fill(ts, kind, side, price, pnl=pnl, commission=commission, reason=reason)
        ds = self._ds()
        ds.lots_traded += 1
        if net := (pnl - commission):
            if net > 0:
                ds.wins += 1
            else:
                ds.losses += 1
        if kind == "tp":
            self.camp_tp += 1

    def _end_campaign(self, ts: int, reason: str) -> None:
        if self.state.campaign_id_seq <= 0 and not self.lots and self.camp_seed_ts == 0:
            return
        self.campaigns.append(
            CampaignRow(
                day=self.cur_day,
                campaign_id=self.state.campaign_id_seq,
                direction="long" if self.direction > 0 else "short",
                bias_at_seed=self.camp_bias,
                seed_ts=self.camp_seed_ts,
                end_ts=ts,
                end_reason=reason,
                lots_max=self.camp_max_lots,
                net_dollars=self.camp_net,
                commission=self.camp_comm,
                n_tp=self.camp_tp,
                n_park=self.camp_park,
            )
        )
        ds = self._ds()
        ds.campaigns += 1
        self.lots.clear()
        self.park_price = None
        self.hl_lock = False
        self.camp_seed_ts = 0
        self.camp_net = 0.0
        self.camp_comm = 0.0
        self.camp_tp = 0
        self.camp_park = 0
        self.camp_max_lots = 0
        if reason in ("stop", "server_stop"):
            self.state.need_arm = True
            self.state.ref_low = self.state.ref_high = None
            self.state.bars_since_low = self.state.bars_since_high = 0

    def _flatten(self, price: float, ts: int, reason: str) -> None:
        slip_pts = self.p.slip_ticks * TICK_SIZE
        for lot in list(self.lots):
            fill_price = rt(price - lot.direction * slip_pts)
            self._close_lot(lot, fill_price, ts, "flatten" if reason.startswith("flatten") else reason, reason)
        self._end_campaign(ts, reason)

    def _seed(self, price: float, ts: int, direction: int) -> None:
        self.state.campaign_id_seq += 1
        self.direction = direction
        self.camp_bias = self.state.bias or "warming"
        self.camp_seed_ts = ts
        self.camp_net = 0.0
        self.camp_comm = 0.0
        self.camp_tp = 0
        self.camp_park = 0
        slip_pts = self.p.slip_ticks * TICK_SIZE
        entry = rt(price + direction * slip_pts)
        tp = rt(entry + direction * self.p.tp_pts)
        self.lots = [Lot(entry=entry, tp=tp, direction=direction)]
        self.camp_max_lots = 1
        self.park_price = None
        self.hl_lock = False
        self.state.need_arm = False
        self._book_realized(0.0, COMMISSION_PER_SIDE)
        side = "buy" if direction > 0 else "sell"
        self._record_fill(ts, "seed", side, entry, commission=COMMISSION_PER_SIDE, reason="seed")

    def _add_park(self, price: float, ts: int) -> None:
        entry = rt(price)
        tp = rt(entry + self.direction * self.p.tp_pts)
        self.lots.append(Lot(entry=entry, tp=tp, direction=self.direction))
        self.camp_max_lots = max(self.camp_max_lots, len(self.lots))
        self.camp_park += 1
        self.park_price = None
        self._book_realized(0.0, COMMISSION_PER_SIDE)
        side = "buy" if self.direction > 0 else "sell"
        self._record_fill(ts, "park", side, entry, commission=COMMISSION_PER_SIDE, reason="park")

    def _on_hl_event(self) -> None:
        if self.lots:
            self.hl_lock = True
            self.park_price = None

    def on_bar_close(self, bar: Bar15, dt: datetime) -> None:
        self.state.closes.append(bar.c)
        self.state.atr.on_bar(bar.h, bar.l, bar.c)
        assert self.state.pivots is not None
        self.state.pivots.on_bar(bar.h, bar.l)
        fired = self.state.extremes.on_bar(dt, bar.h, bar.l)
        if any(x in ("DH", "DL", "WH", "WL") for x in fired):
            self._on_hl_event()
        # arm counters
        if self.state.ref_low is None or bar.l < self.state.ref_low:
            self.state.ref_low, self.state.bars_since_low = bar.l, 0
        else:
            self.state.bars_since_low += 1
        if self.state.ref_high is None or bar.h > self.state.ref_high:
            self.state.ref_high, self.state.bars_since_high = bar.h, 0
        else:
            self.state.bars_since_high += 1
        self._update_bias()

    def on_tick(self, ts: int, price: float, dt: datetime) -> None:
        minute = dt.hour * 60 + dt.minute
        self._on_tick_fast(
            ts,
            price,
            session_day_id(dt).toordinal(),
            window_open_ct(dt),
            entries_allowed_ct(dt),
            bool(_NO_TRADE_LUT[minute]),
        )

    def _on_tick_fast(
        self,
        ts: int,
        price: float,
        sid_ord: int,
        win_open: bool,
        entries_ok: bool,
        no_trade: bool,
    ) -> None:
        if self._session_ord != sid_ord:
            self._roll_day_risk_ord(sid_ord)

        lots = self.lots
        if lots:
            open_pnl = sum((price - lot.entry) * lot.direction * POINT_VALUE for lot in lots)
        else:
            open_pnl = 0.0
        eq = self.equity + open_pnl
        rel_eq = eq - self.day_start_equity
        if rel_eq < self._min_eq_today:
            self._min_eq_today = rel_eq
        dd = self.day_peak - eq
        if dd > self._max_dd_today:
            self._max_dd_today = dd
        rdd = self.day_start_equity - self.equity
        if rdd > self._realized_dd_today:
            self._realized_dd_today = rdd

        pivots = self.state.pivots
        assert pivots is not None
        p = self.p
        pivots.check_breakout(price, p.pivot_cd)

        if self.state.extremes.live_break(price):
            self._on_hl_event()

        # Session flatten
        if lots and not win_open:
            self._flatten(price, ts, "flatten_session")
            return

        total = self.realized + open_pnl
        if total > self.day_peak:
            self.day_peak = total

        # Daily hard / kill
        if not self.halted:
            if total <= -p.daily_kill:
                self._flatten(price, ts, "daily_kill")
                self.halted = True
                return
            if total >= p.hard_cap:
                self._flatten(price, ts, "hard_cap")
                self.halted = True
                return
            if total >= p.soft_cap:
                self.soft_capped = True
                self.park_price = None

        # Campaign software stop
        if lots and open_pnl <= -p.stop_dollars:
            self._flatten(price, ts, "stop")
            return

        # Server stop backup (avg entry)
        if lots and p.server_stop > 0:
            n = len(lots)
            avg = sum(l.entry for l in lots) / n
            stop_dist = p.server_stop / (POINT_VALUE * n)
            if self.direction > 0 and price <= avg - stop_dist:
                self._flatten(price, ts, "server_stop")
                return
            if self.direction < 0 and price >= avg + stop_dist:
                self._flatten(price, ts, "server_stop")
                return

        # Take-profits (resting limit touch — unslipped)
        if lots:
            for lot in list(lots):
                hit = price >= lot.tp if lot.direction > 0 else price <= lot.tp
                if hit:
                    self._close_lot(lot, lot.tp, ts, "tp", "tp")
            if not self.lots:
                self._end_campaign(ts, "tp_flat")
                # after TP flat, arm is NOT reset (matches live)
                return
            # optional re-anchor
            if p.reanchor_park and self.park_price is not None:
                new_px = self._next_park_price(price)
                if new_px is not None:
                    self.park_price = new_px

        # Park fill (resting limit touch — unslipped)
        if (
            self.lots
            and self.park_price is not None
            and not self.hl_lock
            and not self.soft_capped
            and not self.halted
        ):
            d = self.direction
            filled = price <= self.park_price if d > 0 else price >= self.park_price
            if filled and len(self.lots) < p.max_lots:
                self._add_park(self.park_price, ts)

        # Cancel park if bias flipped against campaign
        if self.lots and p.follow_bias:
            need = "UP" if self.direction > 0 else "DOWN"
            if self.state.bias != need:
                self.park_price = None

        # Place / refresh park
        if (
            self.lots
            and self.park_price is None
            and not self.hl_lock
            and not self.soft_capped
            and not self.halted
            and not no_trade
            and entries_ok
            and win_open
            and len(self.lots) < p.max_lots
        ):
            if p.follow_bias:
                need = "UP" if self.direction > 0 else "DOWN"
                if self.state.bias != need:
                    return
            if ts - self._last_park_place_ts >= self._park_cooldown_100ns:
                px = self._next_park_price(price)
                if px is not None:
                    self.park_price = px
                    self._last_park_place_ts = ts

        # Seed new campaign
        if self.lots or self.halted or self.soft_capped:
            return
        if not win_open or not entries_ok or no_trade:
            return
        if self._hl_blocks_seed() or self._atr_blocks():
            return
        want = self._want_dir()
        if p.follow_bias and want == 0:
            return
        if not p.follow_bias:
            want = 1
        if pivots.blocks(want):
            return
        if self.state.need_arm and not self._is_armed(want):
            return
        if ts - self._last_seed_ts < self._seed_cooldown_100ns:
            return
        self._last_seed_ts = ts
        self._seed(price, ts, want)

    def _feed_session_numba(
        self,
        day: str,
        stamps: np.ndarray,
        prices: np.ndarray,
        dense: bool,
    ) -> None:
        stamps_i64 = np.ascontiguousarray(stamps, dtype=np.int64)
        prices_f64 = np.ascontiguousarray(prices, dtype=np.float64)
        bar_t_ends, _bar_o, bar_h, bar_l, bar_c = _build_15s_bar_arrays(stamps_i64, prices_f64)
        tick_sid, tick_win_open, tick_ent_ok, tick_no_trade = _ct_tick_arrays(stamps_i64)
        bar_sid, bar_wid = _ct_bar_sid_wid(bar_t_ends)

        st = self.state
        assert st.pivots is not None
        piv = st.pivots
        ext = st.extremes
        atr = st.atr
        p = self.p

        closes_buf = np.zeros(2000, dtype=np.float64)
        c_list = list(st.closes)
        if c_list:
            closes_buf[: len(c_list)] = c_list
        closes_len_arr = np.array([len(c_list)], dtype=np.int64)
        closes_head_arr = np.array([0], dtype=np.int64)

        piv_cap = piv.left + piv.right + 40
        piv_h_buf = np.zeros(piv_cap, dtype=np.float64)
        piv_l_buf = np.zeros(piv_cap, dtype=np.float64)
        p_list = list(piv.bars)
        for k, (bh, bl) in enumerate(p_list):
            piv_h_buf[k] = bh
            piv_l_buf[k] = bl
        piv_len_arr = np.array([len(p_list)], dtype=np.int64)
        piv_head_arr = np.array([0], dtype=np.int64)

        tr_buf = np.zeros(ATR_LEN, dtype=np.float64)
        for k, tv in enumerate(atr._tr_buf):
            tr_buf[k] = tv
        tr_len_arr = np.array([len(atr._tr_buf)], dtype=np.int64)

        lot_cap = max(64, p.max_lots + len(self.lots) + 4)
        lot_entry = np.zeros(lot_cap, dtype=np.float64)
        lot_tp = np.zeros(lot_cap, dtype=np.float64)
        lot_dir = np.zeros(lot_cap, dtype=np.int64)
        for k, lot in enumerate(self.lots):
            lot_entry[k] = lot.entry
            lot_tp[k] = lot.tp
            lot_dir[k] = lot.direction

        def _f(v: Optional[float]) -> float:
            return np.nan if v is None else float(v)

        fstate = np.array(
            [
                _f(atr.prev_close),
                _f(atr.atr),
                _f(piv.last_sh),
                _f(piv.last_sl),
                _f(piv.broken_sh),
                _f(piv.broken_sl),
                _f(ext.dh),
                _f(ext.dl),
                _f(ext.wh),
                _f(ext.wl),
                _f(st.sma_fast),
                _f(st.sma_slow),
                _f(st.ref_low),
                _f(st.ref_high),
                _f(self.park_price),
                float(self.realized),
                float(self.day_peak),
                float(self.day_start_equity),
                float(self.equity),
                float(self.camp_net),
                float(self.camp_comm),
                float(self._min_eq_today),
                float(self._max_dd_today),
                float(self._realized_dd_today),
            ],
            dtype=np.float64,
        )
        istate = np.array(
            [
                int(piv.long_cd),
                int(piv.short_cd),
                _date_to_key(ext.sid),
                _wid_to_key(ext.wid),
                int(ext.bars_since),
                _BIAS_CODE.get(st.bias, _BIAS_NONE),
                _BIAS_CODE.get(st._bias_cand, _BIAS_NONE),
                int(st._bias_cand_n),
                int(st.bars_since_low),
                int(st.bars_since_high),
                1 if st.need_arm else 0,
                int(st.campaign_id_seq),
                len(self.lots),
                int(self.direction),
                1 if self.hl_lock else 0,
                1 if self.halted else 0,
                1 if self.soft_capped else 0,
                _date_to_key(self.session_date),
                _CAMP_BIAS_CODE.get(self.camp_bias, -2),
                int(self.camp_seed_ts),
                int(self.camp_tp),
                int(self.camp_park),
                int(self.camp_max_lots),
                int(self._last_seed_ts),
                int(self._last_park_place_ts),
                0,
                0,
                0,
                0,
            ],
            dtype=np.int64,
        )

        (
            f_ts,
            f_kind,
            f_side,
            f_price,
            f_lots_after,
            f_camp_id,
            f_pnl,
            f_comm,
            f_reason,
            c_id,
            c_dir,
            c_bias,
            c_seed_ts,
            c_end_ts,
            c_reason,
            c_lots_max,
            c_net,
            c_comm,
            c_n_tp,
            c_n_park,
            ds_net,
            ds_comm,
            ds_max_intraday_dd,
            ds_max_day_start_dd,
            ds_min_equity,
        ) = _run_session_njit(
            stamps_i64,
            prices_f64,
            tick_sid,
            tick_win_open,
            tick_ent_ok,
            tick_no_trade,
            1 if dense else 0,
            bar_t_ends,
            bar_h,
            bar_l,
            bar_c,
            bar_sid,
            bar_wid,
            float(p.grid_pts),
            float(p.tp_pts),
            int(p.max_lots),
            float(p.max_park_dist),
            int(p.arm_bars),
            float(p.stop_dollars),
            float(p.server_stop),
            float(p.daily_kill),
            float(p.soft_cap),
            float(p.hard_cap),
            int(p.bias_fast),
            int(p.bias_slow),
            int(p.bias_slope),
            int(p.bias_hold),
            int(p.follow_bias),
            int(p.reanchor_park),
            int(p.hl_cooldown),
            float(p.atr_max),
            int(piv.left),
            int(piv.right),
            int(p.pivot_cd),
            1 if p.shorts_enabled else 0,
            int(p.slip_ticks),
            int(self._seed_cooldown_100ns),
            int(self._park_cooldown_100ns),
            closes_buf,
            closes_len_arr,
            closes_head_arr,
            piv_h_buf,
            piv_l_buf,
            piv_len_arr,
            piv_head_arr,
            tr_buf,
            tr_len_arr,
            lot_entry,
            lot_tp,
            lot_dir,
            fstate,
            istate,
        )

        # Unpack events into Python lists
        for k in range(f_ts.shape[0]):
            self.fills.append(
                FillRow(
                    day=day,
                    ts_100ns=int(f_ts[k]),
                    kind=_KIND_CODES[int(f_kind[k])],
                    side="buy" if int(f_side[k]) > 0 else "sell",
                    price=float(f_price[k]),
                    lots_after=int(f_lots_after[k]),
                    campaign_id=int(f_camp_id[k]),
                    pnl_dollars=float(f_pnl[k]),
                    commission=float(f_comm[k]),
                    reason=_REASON_CODES[int(f_reason[k])],
                )
            )
        for k in range(c_id.shape[0]):
            self.campaigns.append(
                CampaignRow(
                    day=day,
                    campaign_id=int(c_id[k]),
                    direction="long" if int(c_dir[k]) > 0 else "short",
                    bias_at_seed=_CAMP_BIAS_STR[int(c_bias[k])],
                    seed_ts=int(c_seed_ts[k]),
                    end_ts=int(c_end_ts[k]),
                    end_reason=_REASON_CODES[int(c_reason[k])],
                    lots_max=int(c_lots_max[k]),
                    net_dollars=float(c_net[k]),
                    commission=float(c_comm[k]),
                    n_tp=int(c_n_tp[k]),
                    n_park=int(c_n_park[k]),
                )
            )

        # Sync state back to Python attributes
        def _opt(v: float) -> Optional[float]:
            return None if np.isnan(v) else float(v)

        atr.prev_close = _opt(fstate[0])
        atr.atr = _opt(fstate[1])
        atr._tr_buf = [float(tr_buf[k]) for k in range(int(tr_len_arr[0]))]

        piv.last_sh = _opt(fstate[2])
        piv.last_sl = _opt(fstate[3])
        piv.broken_sh = _opt(fstate[4])
        piv.broken_sl = _opt(fstate[5])
        piv.long_cd = int(istate[0])
        piv.short_cd = int(istate[1])
        piv.bars.clear()
        plen = int(piv_len_arr[0])
        phead = int(piv_head_arr[0])
        for k in range(plen):
            pos = (phead + k) % piv_cap
            piv.bars.append((float(piv_h_buf[pos]), float(piv_l_buf[pos])))

        ext.dh = _opt(fstate[6])
        ext.dl = _opt(fstate[7])
        ext.wh = _opt(fstate[8])
        ext.wl = _opt(fstate[9])
        ext.sid = _key_to_date(int(istate[2]))
        ext.wid = _key_to_wid(int(istate[3]))
        ext.bars_since = int(istate[4])

        st.closes.clear()
        clen = int(closes_len_arr[0])
        chead = int(closes_head_arr[0])
        for k in range(clen):
            st.closes.append(float(closes_buf[(chead + k) % 2000]))

        st.sma_fast = _opt(fstate[10])
        st.sma_slow = _opt(fstate[11])
        st.ref_low = _opt(fstate[12])
        st.ref_high = _opt(fstate[13])
        st.bias = _BIAS_STR[int(istate[5])]
        st._bias_cand = _BIAS_STR[int(istate[6])]
        st._bias_cand_n = int(istate[7])
        st.bars_since_low = int(istate[8])
        st.bars_since_high = int(istate[9])
        st.need_arm = bool(istate[10])
        st.campaign_id_seq = int(istate[11])

        n_lots = int(istate[12])
        self.lots = [
            Lot(entry=float(lot_entry[k]), tp=float(lot_tp[k]), direction=int(lot_dir[k]))
            for k in range(n_lots)
        ]
        self.direction = int(istate[13])
        self.park_price = _opt(fstate[14])
        self.hl_lock = bool(istate[14])
        self.halted = bool(istate[15])
        self.soft_capped = bool(istate[16])
        self.realized = float(fstate[15])
        self.day_peak = float(fstate[16])
        self.day_start_equity = float(fstate[17])
        self.equity = float(fstate[18])
        self.session_date = _key_to_date(int(istate[17]))
        self._session_ord = self.session_date.toordinal() if self.session_date is not None else -1
        self.camp_bias = _CAMP_BIAS_STR[int(istate[18])]
        self.camp_seed_ts = int(istate[19])
        self.camp_net = float(fstate[19])
        self.camp_comm = float(fstate[20])
        self.camp_tp = int(istate[20])
        self.camp_park = int(istate[21])
        self.camp_max_lots = int(istate[22])
        self._min_eq_today = float(fstate[21])
        self._max_dd_today = float(fstate[22])
        self._realized_dd_today = float(fstate[23])
        self._last_seed_ts = int(istate[23])
        self._last_park_place_ts = int(istate[24])

        ds = self._ds()
        ds.net_dollars += float(ds_net)
        ds.commission += float(ds_comm)
        ds.campaigns += int(istate[25])
        ds.lots_traded += int(istate[26])
        ds.wins += int(istate[27])
        ds.losses += int(istate[28])
        ds.max_intraday_dd = max(ds.max_intraday_dd, float(ds_max_intraday_dd))
        ds.max_day_start_dd = max(ds.max_day_start_dd, float(ds_max_day_start_dd))
        ds.min_equity = min(ds.min_equity, float(ds_min_equity))

    def feed_session(
        self,
        day: str,
        stamps: np.ndarray,
        last_ticks: np.ndarray,
        *,
        tick_exact: bool = True,
    ) -> None:
        """Process one session file (prices in quarter-tick integers).

        When ``tick_exact`` and the tape is denser than ~1s, flat periods only
        evaluate the last print of each second (seed timing ≈ live poll). Open
        campaigns still walk every print so stops/TPs/parks stay tick-exact.
        """
        self.cur_day = day
        if day not in self.day_stats:
            self.day_stats[day] = DayStats(day=day)
        n = int(stamps.size)
        if n == 0:
            return
        prices = last_ticks.astype(np.float64) * TICK_SIZE
        n = int(stamps.size)
        dense = False
        if tick_exact and n > 1000:
            span_s = max(1.0, (int(stamps[-1]) - int(stamps[0])) / 10_000_000.0)
            dense = (n / span_s) > 3.0

        if self.use_numba:
            self._feed_session_numba(day, stamps, prices, dense)
            return

        bars = build_15s_bars(stamps, prices)
        # Vectorized CT calendar decomposition once per session (eliminates millions of
        # per-tick Timestamp.to_pydatetime() and ZoneInfo allocations).
        import pandas as pd

        idx = pd.to_datetime(stamps // 10, unit="us", utc=True).tz_convert(CT)
        sid_ords = (
            (idx.tz_localize(None) + pd.Timedelta(hours=_SESSION_ROLL_HOURS))
            .to_numpy()
            .astype("datetime64[D]")
            .astype(np.int64)
            + _EPOCH_ORDINAL
        )
        minutes = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int32)
        wds = idx.day_of_week.to_numpy(dtype=np.int32)

        win_open = ~((minutes >= _FLATTEN_MIN) & (minutes < _REOPEN_MIN))
        win_open[wds == 5] = False
        m_sun = wds == 6
        if np.any(m_sun):
            win_open[m_sun] = minutes[m_sun] >= _REOPEN_MIN
        m_fri = wds == 4
        if np.any(m_fri):
            win_open[m_fri] = minutes[m_fri] < _FLATTEN_MIN
        entries_ok = ~((minutes >= _NO_NEW_ENTRY_MIN) & (minutes < _REOPEN_MIN))
        no_trade = _NO_TRADE_LUT[minutes]

        # Convert to Python lists once so the inner loop avoids NumPy scalar boxing overhead.
        stamps_l = stamps.tolist()
        prices_l = prices.tolist()
        sid_l = sid_ords.tolist()
        win_l = win_open.tolist()
        ent_l = entries_ok.tolist()
        nt_l = no_trade.tolist()

        # Precompute bar close datetimes once (~5k bars vs millions of ticks).
        n_bars = len(bars)
        bar_dts = (
            pd.to_datetime(
                np.fromiter((b.t_end_100ns - 1 for b in bars), dtype=np.int64, count=n_bars) // 10,
                unit="us",
                utc=True,
            )
            .tz_convert(CT)
            .to_pydatetime()
            if n_bars
            else ()
        )

        bar_i = 0
        last_flat_sec = -1
        on_bar_close = self.on_bar_close
        on_tick_fast = self._on_tick_fast
        for i in range(n):
            ts = stamps_l[i]
            while bar_i < n_bars and bars[bar_i].t_end_100ns <= ts:
                on_bar_close(bars[bar_i], bar_dts[bar_i])
                bar_i += 1
            if dense and not self.lots:
                sec = ts // 10_000_000
                if i + 1 < n and stamps_l[i + 1] // 10_000_000 == sec:
                    continue
                if sec == last_flat_sec:
                    continue
                last_flat_sec = sec
            on_tick_fast(ts, prices_l[i], sid_l[i], win_l[i], ent_l[i], nt_l[i])
        while bar_i < n_bars:
            on_bar_close(bars[bar_i], bar_dts[bar_i])
            bar_i += 1
        ds = self._ds()
        ds.max_intraday_dd = max(ds.max_intraday_dd, self._max_dd_today)
        ds.max_day_start_dd = max(ds.max_day_start_dd, self._realized_dd_today)
        ds.min_equity = min(ds.min_equity, self._min_eq_today)

    def finalize(self, last_price: Optional[float] = None, last_ts: int = 0) -> None:
        if self.lots and last_price is not None:
            self._flatten(last_price, last_ts, "flatten_eof")


def summarize_run(
    engine: SwingArmEngine,
    *,
    profile: str,
    dataset: str,
) -> dict:
    days = sorted(engine.day_stats.values(), key=lambda d: d.day)
    nets = [d.net_dollars for d in days]
    trades = sum(d.campaigns for d in days)
    lots = sum(d.lots_traded for d in days)
    wins = sum(d.wins for d in days)
    losses = sum(d.losses for d in days)
    decided = wins + losses
    win_rate = wins / decided if decided else 0.0
    gross_win = sum(
        max(0.0, c.net_dollars) for c in engine.campaigns
    )
    gross_loss = sum(
        min(0.0, c.net_dollars) for c in engine.campaigns
    )
    pf = (gross_win / abs(gross_loss)) if gross_loss < 0 else (float("inf") if gross_win > 0 else 0.0)
    net = sum(nets)
    # Prop-firm day tuples in cents (match sweep.analyze_prop_firm)
    prop_days = []
    for d in days:
        prop_days.append(
            (
                d.day,
                int(round(d.net_dollars * 100)),
                int(round(d.max_intraday_dd * 100)),
                int(round(d.min_equity * 100)),
                int(round(d.max_day_start_dd * 100)),
            )
        )
    from sweep import analyze_prop_firm

    xfa = analyze_prop_firm(prop_days, mode="xfa")
    combine = analyze_prop_firm(prop_days, mode="combine")
    return {
        "profile": profile,
        "dataset": dataset,
        "sessions": len(days),
        "net_dollars": round(net, 2),
        "commission": round(sum(d.commission for d in days), 2),
        "campaigns": trades,
        "lots_closed": lots,
        "win_rate": round(win_rate, 4),
        "profit_factor": round(pf, 4) if pf != float("inf") else None,
        "avg_campaign": round(net / trades, 2) if trades else 0.0,
        "max_close_dd": xfa["max_close_dd"],
        "max_day_start_dd": xfa["max_day_start_dd"],
        "max_eod_dd": xfa["max_eod_dd"],
        "worst_day": xfa["worst_day"],
        "xfa_eval_d1": xfa["eval_d1"],
        "xfa_pass_rate": xfa["pass_rate"],
        "combine_eval_d1": combine["eval_d1"],
        "combine_pass_rate": combine["pass_rate"],
        "params": asdict(engine.p),
    }
