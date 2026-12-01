"""Session CVD for the live engine.

Lee-Ready signing matches `analyze_cvd_va.lee_ready_cvd`. Slope is the CVD
change over the lookback. Swing divergence is the half-window rule from
`analyze_cvd_va.swing_divergence` (price LL + CVD HL for longs, HH + CVD LH
for shorts).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

# 100ns ticks per second — same clock as sweep.timestamp_100ns.
_TICKS_PER_SEC = 10_000_000
# Research divergence returns 0 until the window has this many prints.
_MIN_PRINTS = 20
# Filters are clamped to 3600s in main.set_cvd_filters; keep a little extra.
_RETAIN_SECS = 3700


@dataclass(frozen=True)
class CvdSnapshot:
    ready: bool
    samples: int
    cvd: int
    slope: float
    slope_aligned: bool
    swing_div: int


class CvdTracker:
    """Running RTH cumulative volume delta and entry-filter snapshots."""

    def __init__(self) -> None:
        self._ts: list[int] = []
        self._px: list[int] = []
        self._cvd: list[int] = []
        self._acc = 0
        self._prev_sign = 1
        self._bid: int | None = None
        self._ask: int | None = None

    def set_bbo(self, bid_ticks: int | None, ask_ticks: int | None) -> None:
        """Update the cached best bid and/or ask (ticks). None leaves that side."""
        if bid_ticks is not None and bid_ticks > 0:
            self._bid = int(bid_ticks)
        if ask_ticks is not None and ask_ticks > 0:
            self._ask = int(ask_ticks)

    def reset(self) -> None:
        """Drop the session series. Called on the ET date roll."""
        self._ts.clear()
        self._px.clear()
        self._cvd.clear()
        self._acc = 0
        self._prev_sign = 1

    def add(
        self,
        price: int,
        volume: int,
        timestamp_100ns: int,
        *,
        bid_ticks: int | None = None,
        ask_ticks: int | None = None,
    ) -> None:
        if volume <= 0 or price <= 0:
            return
        if bid_ticks is not None or ask_ticks is not None:
            self.set_bbo(bid_ticks, ask_ticks)
        sign = self._classify(int(price))
        self._prev_sign = sign
        self._acc += sign * int(volume)
        ts = int(timestamp_100ns)
        self._ts.append(ts)
        self._px.append(int(price))
        self._cvd.append(self._acc)
        self._trim(ts)

    def snapshot(
        self,
        direction: int,
        *,
        slope_secs: int,
        div_secs: int,
    ) -> CvdSnapshot:
        n = len(self._ts)
        if n == 0:
            return CvdSnapshot(False, 0, 0, 0.0, False, 0)
        slope_secs = max(1, int(slope_secs))
        div_secs = max(1, int(div_secs))
        i = n - 1
        slope = self._slope(i, slope_secs)
        aligned = (direction > 0 and slope > 0) or (direction < 0 and slope < 0)
        swing = self._swing_div(i, direction, div_secs)
        window = max(slope_secs, div_secs)
        samples = i - self._window_start(i, window) + 1
        return CvdSnapshot(
            ready=samples >= _MIN_PRINTS,
            samples=n,
            cvd=self._cvd[i],
            slope=slope,
            slope_aligned=aligned,
            swing_div=swing,
        )

    def allows_entry(
        self,
        direction: int,
        *,
        require_slope: bool,
        require_div: bool,
        slope_secs: int,
        div_secs: int,
    ) -> tuple[bool, str, CvdSnapshot]:
        """Return (ok, reason, snapshot). Filters off always allows the entry."""
        snap = self.snapshot(direction, slope_secs=slope_secs, div_secs=div_secs)
        if not require_slope and not require_div:
            return True, "cvd_ok", snap
        if not snap.ready:
            return False, "cvd_not_ready", snap
        if require_slope and not snap.slope_aligned:
            return False, "cvd_slope_opposed", snap
        if require_div and snap.swing_div != 1:
            return False, "cvd_no_divergence", snap
        return True, "cvd_ok", snap

    def _classify(self, price: int) -> int:
        bid = self._bid
        ask = self._ask
        if bid is not None and ask is not None and ask >= bid:
            if price >= ask:
                return 1
            if price <= bid:
                return -1
            mid = (bid + ask) // 2
            if price > mid:
                return 1
            if price < mid:
                return -1
            return self._prev_sign
        if len(self._px) == 0:
            return self._prev_sign
        prev = self._px[-1]
        if price > prev:
            return 1
        if price < prev:
            return -1
        return self._prev_sign

    def _window_start(self, i: int, lookback_secs: int) -> int:
        if i <= 0:
            return 0
        target = self._ts[i] - lookback_secs * _TICKS_PER_SEC
        # First index with ts > target, then step back so ts[j] <= target
        # when one exists — same as analyze_cvd_va._window_start.
        j = bisect.bisect_right(self._ts, target, 0, i + 1)
        return j - 1 if j > 0 else 0

    def _slope(self, i: int, lookback_secs: int) -> float:
        j = self._window_start(i, lookback_secs)
        return float(self._cvd[i] - self._cvd[j])

    def _swing_div(self, i: int, direction: int, swing_secs: int) -> int:
        if i <= 1 or direction == 0:
            return 0
        j0 = self._window_start(i, swing_secs)
        px = self._px[j0 : i + 1]
        cvd = self._cvd[j0 : i + 1]
        if len(px) < _MIN_PRINTS:
            return 0
        mid = len(px) // 2
        if direction > 0:
            early = _argmin(px[:mid])
            late = mid + _argmin(px[mid:])
            px_ll = px[late] <= px[early]
            cvd_hl = cvd[late] > cvd[early]
            if px_ll and cvd_hl:
                return 1
            if px_ll and not cvd_hl:
                return -1
            return 0
        early = _argmax(px[:mid])
        late = mid + _argmax(px[mid:])
        px_hh = px[late] >= px[early]
        cvd_lh = cvd[late] < cvd[early]
        if px_hh and cvd_lh:
            return 1
        if px_hh and not cvd_lh:
            return -1
        return 0

    def _trim(self, newest: int) -> None:
        if len(self._ts) < 4096:
            return
        cutoff = newest - _RETAIN_SECS * _TICKS_PER_SEC
        drop = bisect.bisect_right(self._ts, cutoff)
        # Keep the print at-or-before the cutoff so a full-window slope
        # still has an anchor.
        if drop > 1:
            del self._ts[: drop - 1]
            del self._px[: drop - 1]
            del self._cvd[: drop - 1]


def _argmin(values: list[int]) -> int:
    best_i = 0
    best = values[0]
    for i in range(1, len(values)):
        if values[i] < best:
            best = values[i]
            best_i = i
    return best_i


def _argmax(values: list[int]) -> int:
    best_i = 0
    best = values[0]
    for i in range(1, len(values)):
        if values[i] > best:
            best = values[i]
            best_i = i
    return best_i
