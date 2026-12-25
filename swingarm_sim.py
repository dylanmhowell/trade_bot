"""Offline SwingArm Grid v3.4 engine for MNQ 1s/tick research.

Faithful to the live bot's signal clock (15s bars) and campaign geometry.
Fill model is research-grade: limit parks/TPs fill on last-print (or 1s last)
touch; seeds fill at the current last. No broker queue / API lag.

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

CT = ZoneInfo("America/Chicago")
UTC = timezone.utc

BAR_SECONDS = 15
ATR_LEN = 10
TICK_SIZE = 0.25
POINT_VALUE = 2.0  # MNQ $/pt
COMMISSION_PER_SIDE = 0.50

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
_SEVEN_HOURS_NS = 7 * 3600 * 1_000_000_000
_NO_NEW_ENTRY_MIN = 14 * 60 + 50
_FLATTEN_MIN = 15 * 60 + 5
_REOPEN_MIN = 17 * 60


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


def session_id_ct(dt: datetime) -> date:
    return (dt + timedelta(hours=7)).date()


def week_id_ct(dt: datetime) -> Tuple[int, int]:
    return tuple((dt + timedelta(hours=7)).date().isocalendar())[:2]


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


def build_15s_bars(stamps: np.ndarray, prices_pts: np.ndarray) -> List[Bar15]:
    """Aggregate last-prints into completed 15s OHLC bars (close = last print)."""
    n = int(stamps.size)
    if n == 0:
        return []
    # Floor each stamp to 15s bucket in UTC epoch seconds (vectorized).
    sec = (stamps // 10_000_000).astype(np.int64)
    bucket = (sec // BAR_SECONDS) * BAR_SECONDS
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    if n > 1:
        change[1:] = bucket[1:] != bucket[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    t_ends = ((bucket[starts] + BAR_SECONDS) * 10_000_000).tolist()
    opens = prices_pts[starts].tolist()
    highs = np.maximum.reduceat(prices_pts, starts).tolist()
    lows = np.minimum.reduceat(prices_pts, starts).tolist()
    closes = prices_pts[ends - 1].tolist()
    return [
        Bar15(t_end_100ns=te, o=o, h=h, l=l, c=c)
        for te, o, h, l, c in zip(t_ends, opens, highs, lows, closes)
    ]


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
        sid, wid = session_id_ct(dt), week_id_ct(dt)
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


class SwingArmEngine:
    """Stateful simulator; call feed_session() per day file in chronological order."""

    def __init__(self, params: SwingArmParams):
        self.p = params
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
        if self.session_date == sid_ord:
            return
        # close prior day stats peaks
        if self.cur_day:
            ds = self._ds()
            ds.max_intraday_dd = max(ds.max_intraday_dd, self._max_dd_today)
            ds.max_day_start_dd = max(ds.max_day_start_dd, self._realized_dd_today)
            ds.min_equity = min(ds.min_equity, self._min_eq_today)
        self.session_date = sid_ord
        self.realized = 0.0
        self.day_peak = 0.0
        self.day_start_equity = self.equity
        self.halted = False
        self.soft_capped = False
        self._min_eq_today = 0.0
        self._max_dd_today = 0.0
        self._realized_dd_today = 0.0

    def _roll_day_risk(self, dt: datetime) -> None:
        self._roll_day_risk_ord(session_id_ct(dt).toordinal())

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
        for lot in list(self.lots):
            self._close_lot(lot, price, ts, "flatten" if reason.startswith("flatten") else reason, reason)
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
        entry = rt(price)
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
            session_id_ct(dt).toordinal(),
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
        if self.session_date != sid_ord:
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

        # Take-profits (touch)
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

        # Park fill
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
        bars = build_15s_bars(stamps, prices)
        # Vectorized CT calendar decomposition once per session (eliminates millions of
        # per-tick Timestamp.to_pydatetime() and ZoneInfo allocations).
        import pandas as pd

        idx = pd.to_datetime(stamps // 10, unit="us", utc=True).tz_convert(CT)
        sid_ords = (
            (idx.tz_localize(None) + pd.Timedelta(hours=7))
            .to_numpy()
            .astype("datetime64[D]")
            .astype(np.int64)
            + _EPOCH_ORDINAL
        )
        minutes = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int32)
        wds = idx.dayofweek.to_numpy(dtype=np.int32)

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
        dense = False
        if tick_exact and n > 1000:
            span_s = max(1.0, (stamps_l[-1] - stamps_l[0]) / 10_000_000.0)
            dense = (n / span_s) > 3.0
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
