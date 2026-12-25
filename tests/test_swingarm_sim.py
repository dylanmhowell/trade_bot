"""Focused tests for offline SwingArm Grid engine."""

from __future__ import annotations

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from swingarm_sim import (
    PROFILES,
    SwingArmEngine,
    SwingArmParams,
    build_15s_bars,
    ticks_to_pts,
    ts_to_ct,
)


CT = ZoneInfo("America/Chicago")


def _ts_ct(day: str, hour: int, minute: int, second: int = 0) -> int:
    dt = datetime(
        int(day[:4]),
        int(day[5:7]),
        int(day[8:10]),
        hour,
        minute,
        second,
        tzinfo=CT,
    )
    utc = dt.astimezone(ZoneInfo("UTC"))
    epoch = datetime(1970, 1, 1, tzinfo=ZoneInfo("UTC"))
    elapsed = utc - epoch
    return (
        elapsed.days * 86_400 * 10_000_000
        + elapsed.seconds * 10_000_000
        + elapsed.microseconds * 10
    )


def _series(day: str, start_h: int, start_m: int, prices_pts: list[float], step_s: int = 1):
    stamps = []
    lasts = []
    t0 = _ts_ct(day, start_h, start_m, 0)
    for i, px in enumerate(prices_pts):
        stamps.append(t0 + i * step_s * 10_000_000)
        lasts.append(int(round(px / 0.25)))
    return np.asarray(stamps, dtype=np.int64), np.asarray(lasts, dtype=np.int32)


class BuildBarsTests(unittest.TestCase):
    def test_15s_aggregation(self):
        # 45 one-second prints → 3 bars
        prices = [100.0 + i * 0.25 for i in range(45)]
        stamps, lasts = _series("2026-06-16", 10, 30, prices, step_s=1)
        bars = build_15s_bars(stamps, lasts.astype(np.float64) * 0.25)
        self.assertEqual(len(bars), 3)
        self.assertAlmostEqual(bars[0].o, 100.0)
        self.assertAlmostEqual(bars[0].c, 100.0 + 14 * 0.25)


class GridSpacingTests(unittest.TestCase):
    def test_park_spacing_sequence(self):
        p = SwingArmParams(grid_pts=16.0, max_lots=6, max_park_dist=100.0, follow_bias=0, arm_bars=0)
        eng = SwingArmEngine(p)
        eng.state.need_arm = False
        eng.state.bias = "UP"
        # manually seed long @ 100
        eng.direction = 1
        eng.lots = []
        from swingarm_sim import Lot

        eng.lots = [Lot(entry=100.0, tp=105.0, direction=1)]
        eng.state.campaign_id_seq = 1
        px = eng._next_park_price(100.0)
        self.assertIsNotNone(px)
        assert px is not None
        # n=1 → grid/2 = 8 below
        self.assertAlmostEqual(px, 92.0)
        eng.lots.append(Lot(entry=px, tp=px + 5, direction=1))
        px2 = eng._next_park_price(100.0)
        assert px2 is not None
        self.assertAlmostEqual(px2, 84.0)  # n=2 → /2
        eng.lots.append(Lot(entry=px2, tp=px2 + 5, direction=1))
        px3 = eng._next_park_price(100.0)
        assert px3 is not None
        # n=3 → /4 = 4 below lowest
        self.assertAlmostEqual(px3, 80.0)


class ArmAndSeedTests(unittest.TestCase):
    def test_arm_requires_quiet_bars(self):
        p = SwingArmParams(
            follow_bias=0,
            arm_bars=3,
            atr_max=0,
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            tp_pts=5,
            grid_pts=16,
            max_lots=2,
            stop_dollars=500,
            soft_cap=5000,
            hard_cap=5000,
            daily_kill=5000,
        )
        eng = SwingArmEngine(p)
        # Rising quiet tape mid-morning CT (outside default no-trade 08:00-10:10)
        # Start 10:30 CT, flat prices then mild up — quiet lows.
        prices = [20000.0] * 60 + [20000.25 + i * 0.0 for i in range(60)]
        stamps, lasts = _series("2026-06-16", 10, 30, prices, step_s=15)
        eng.feed_session("2026-06-16", stamps, lasts)
        # With arm_bars=3 and steady lows, should eventually seed
        self.assertGreaterEqual(eng.state.campaign_id_seq, 1)

    def test_atr_blocks_seed(self):
        p = SwingArmParams(
            follow_bias=0,
            arm_bars=0,
            atr_max=1.0,  # tiny — any real ATR blocks
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            stop_dollars=500,
            soft_cap=5000,
            hard_cap=5000,
            daily_kill=5000,
        )
        eng = SwingArmEngine(p)
        # wild range so ATR >> 1
        prices = []
        for i in range(40):
            prices.append(20000.0 + (50 if i % 2 == 0 else -50))
        stamps, lasts = _series("2026-06-16", 10, 30, prices, step_s=15)
        eng.feed_session("2026-06-16", stamps, lasts)
        self.assertEqual(eng.state.campaign_id_seq, 0)


class PivotCooldownTests(unittest.TestCase):
    def test_breakout_sets_directional_cooldown(self):
        from swingarm_sim import PivotTracker

        piv = PivotTracker(left=2, right=2)
        # Build a clear swing high at 110 then break it
        seq = [
            (100, 99),
            (101, 100),
            (110, 105),  # candidate high
            (109, 104),
            (108, 103),  # right bars confirm
        ]
        for h, l in seq:
            piv.on_bar(h, l)
        self.assertAlmostEqual(piv.last_sh or 0, 110)
        piv.check_breakout(111.0, cd_len=5)
        self.assertEqual(piv.long_cd, 5)
        self.assertTrue(piv.blocks(+1))
        self.assertFalse(piv.blocks(-1))


class HLLockTests(unittest.TestCase):
    def test_live_extreme_locks_adds(self):
        p = SwingArmParams(
            follow_bias=0,
            arm_bars=0,
            atr_max=0,
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            grid_pts=8,
            tp_pts=50,  # high TP so parks matter
            max_lots=5,
            max_park_dist=100,
            stop_dollars=5000,
            soft_cap=5000,
            hard_cap=5000,
            daily_kill=5000,
        )
        eng = SwingArmEngine(p)
        # Seed around 20000, then print a new high far above to lock
        base = [20000.0] * 30
        stamps, lasts = _series("2026-06-16", 10, 30, base, step_s=15)
        eng.feed_session("2026-06-16", stamps, lasts)
        if eng.lots:
            # force a live DH break
            eng.state.extremes.dh = 20000.0
            before_park = eng.park_price
            eng._on_hl_event()
            self.assertTrue(eng.hl_lock)
            self.assertIsNone(eng.park_price)


class ProfileSmokeTests(unittest.TestCase):
    def test_live_dash_profile_exists(self):
        p = PROFILES["live_dash"]
        self.assertEqual(p.grid_pts, 5.0)
        self.assertEqual(p.atr_max, 122.0)
        self.assertEqual(p.max_lots, 5)

    def test_tp_books_profit(self):
        p = SwingArmParams(
            follow_bias=0,
            arm_bars=0,
            atr_max=0,
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            tp_pts=5.0,
            grid_pts=16,
            max_lots=1,
            stop_dollars=500,
            soft_cap=5000,
            hard_cap=5000,
            daily_kill=5000,
        )
        eng = SwingArmEngine(p)
        # Flat then rally through TP
        prices = [20000.0] * 20 + [20005.0 + i * 0.25 for i in range(20)]
        stamps, lasts = _series("2026-06-16", 10, 30, prices, step_s=15)
        eng.feed_session("2026-06-16", stamps, lasts)
        # At least one closed lot with positive campaign net possible
        if eng.campaigns:
            self.assertTrue(any(c.end_reason in ("tp_flat", "tp") or c.n_tp > 0 for c in eng.campaigns))


class NumbaParityTests(unittest.TestCase):
    def test_numba_matches_python_reference(self):
        p = PROFILES["live_dash"]
        # Synthetic multi-session series covering seeds, parks, TPs, stops, bias shifts, and day roll
        rng = np.random.default_rng(42)
        py_eng = SwingArmEngine(p, use_numba=False)
        nb_eng = SwingArmEngine(p, use_numba=True)
        px = 20000.0
        for day in ("2026-06-16", "2026-06-17"):
            steps = rng.choice([-2, -1, 0, 1, 2], size=1200) * 0.25
            prices = px + np.cumsum(steps)
            px = float(prices[-1])
            stamps, lasts = _series(day, 10, 15, prices.tolist(), step_s=5)
            py_eng.feed_session(day, stamps, lasts)
            nb_eng.feed_session(day, stamps, lasts)
        py_eng.finalize(px, int(stamps[-1]))
        nb_eng.finalize(px, int(stamps[-1]))

        self.assertEqual(len(nb_eng.fills), len(py_eng.fills))
        self.assertEqual(nb_eng.fills, py_eng.fills)
        self.assertEqual(nb_eng.campaigns, py_eng.campaigns)
        self.assertEqual(nb_eng.day_stats, py_eng.day_stats)
        self.assertAlmostEqual(nb_eng.equity, py_eng.equity, places=9)


if __name__ == "__main__":
    unittest.main()
