"""Unit tests for the informational past-hour 5-minute ATR indicator."""

from __future__ import annotations

import asyncio
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import main
from live_tick_store import EASTERN
from strategy_modes import RollingFiveMinAtrTracker
from topstep_live import seed_atr_5m_from_bars


class RollingFiveMinAtrTrackerTests(unittest.TestCase):
    def test_accumulates_ticks_into_5m_bars_and_rolls_over_1h_window(self):
        tracker = RollingFiveMinAtrTracker()
        base_ts = datetime(2026, 12, 11, 9, 30, 0, tzinfo=EASTERN)

        # Feed 14 five-minute bars (bars 0..13) with known ranges:
        # Bar k has low=80000, high=80000 + (k + 1) * 4 ticks (i.e. k+1 points), close=80000.
        # Since every bar closes at 80000 and starts at 80000, TR == high - low == (k+1) pts.
        for k in range(14):
            t0 = base_ts + timedelta(minutes=5 * k)
            tracker.add_tick(80000, t0)
            tracker.add_tick(80000 + (k + 1) * 4, t0 + timedelta(minutes=2))
            tracker.add_tick(80000, t0 + timedelta(minutes=4))

        # Bar 13 is currently forming (10:35..10:40); completed bars within the past hour
        # before 10:35 are bars 1..12 (09:35..10:30), 12 bars with ranges 2..13 pts.
        snap = tracker.snapshot()
        self.assertEqual(snap["bars"], 12)
        self.assertEqual(snap["window_bars"], 12)
        self.assertTrue(snap["warm"])
        expected_mean_pts = sum(range(2, 14)) / 12.0  # 7.5 pts
        self.assertAlmostEqual(snap["pts"], expected_mean_pts, places=2)
        self.assertAlmostEqual(snap["current_bar_range_pts"], 14.0, places=2)

    def test_true_range_includes_gap_from_previous_close(self):
        tracker = RollingFiveMinAtrTracker()
        t0 = datetime(2026, 12, 11, 10, 0, 0, tzinfo=EASTERN)
        # Bar 0: 10:00..10:05, range 80000..80008 (2 pts), close 80008
        tracker.add_bar(80008, 80000, 80008, t0)
        # Bar 1: 10:05..10:10, gaps up to 80020..80024 (HL=1 pt, |H-prev_c|=16 ticks=4 pts)
        tracker.add_bar(80024, 80020, 80024, t0 + timedelta(minutes=5))
        # Bar 2 starts at 10:10 -> closes Bar 1
        tracker.add_bar(80024, 80024, 80024, t0 + timedelta(minutes=10))

        snap = tracker.snapshot()
        self.assertEqual(snap["bars"], 2)
        self.assertFalse(snap["warm"])
        # Mean of 2.0 pt and 4.0 pt = 3.0 pt
        self.assertAlmostEqual(snap["pts"], 3.0, places=2)

    def test_non_mutating_snapshot_with_now_closes_elapsed_bar_and_prunes_stale(self):
        tracker = RollingFiveMinAtrTracker()
        t0 = datetime(2026, 12, 11, 10, 0, 0, tzinfo=EASTERN)
        # Single bar 10:00..10:05 of 10 pts (40 ticks)
        tracker.add_bar(80040, 80000, 80020, t0)

        # While still in 10:00..10:05, 0 completed bars
        snap_mid = tracker.snapshot(now=t0 + timedelta(minutes=3))
        self.assertIsNone(snap_mid["pts"])
        self.assertEqual(snap_mid["bars"], 0)
        self.assertAlmostEqual(snap_mid["current_bar_range_pts"], 10.0, places=2)

        # At 10:06, the 10:00 bar has elapsed -> included non-mutatingly
        snap_after = tracker.snapshot(now=t0 + timedelta(minutes=6))
        self.assertEqual(snap_after["bars"], 1)
        self.assertAlmostEqual(snap_after["pts"], 10.0, places=2)

        # At 11:06 (> 60m after 10:00 bucket), the 10:00 bar has aged out
        snap_stale = tracker.snapshot(now=t0 + timedelta(minutes=66))
        self.assertEqual(snap_stale["bars"], 0)
        self.assertIsNone(snap_stale["pts"])

    def test_seed_atr_5m_from_bars_handles_newest_first_order(self):
        tracker = RollingFiveMinAtrTracker()
        t0 = datetime(2026, 12, 11, 10, 0, 0, tzinfo=EASTERN)
        bars = [
            {"t": (t0 + timedelta(minutes=10)).isoformat(), "h": 20010.0, "l": 20005.0, "c": 20008.0},
            {"t": (t0 + timedelta(minutes=5)).isoformat(), "h": 20008.0, "l": 20000.0, "c": 20005.0},
            {"t": t0.isoformat(), "h": 20004.0, "l": 20000.0, "c": 20000.0},
        ]
        used = seed_atr_5m_from_bars(tracker, bars)
        self.assertEqual(used, 3)
        # Completed: 10:00 (4 pt) and 10:05 (8 pt); 10:10 is active
        snap = tracker.snapshot()
        self.assertEqual(snap["bars"], 2)
        self.assertAlmostEqual(snap["pts"], 6.0, places=2)


class EngineAndApiAtr5mTests(unittest.TestCase):
    def test_engine_status_reports_atr_5m_1h_on_ticks(self):
        eng = main.KTwoLot60Engine(strategy_mode="value_area")
        t0 = datetime(2026, 12, 11, 9, 30, 0, tzinfo=EASTERN)
        # Feed 3 bars: 09:30 (6 pt), 09:35 (10 pt), 09:40 (open)
        eng.on_tick(84000, t0, is_rth=True)
        eng.on_tick(84024, t0 + timedelta(minutes=2), is_rth=True)
        eng.on_tick(84000, t0 + timedelta(minutes=4), is_rth=True)

        eng.on_tick(84000, t0 + timedelta(minutes=5), is_rth=True)
        eng.on_tick(84040, t0 + timedelta(minutes=7), is_rth=True)
        eng.on_tick(84000, t0 + timedelta(minutes=9), is_rth=True)

        eng.on_tick(84000, t0 + timedelta(minutes=10), is_rth=True)

        status = eng.get_status()
        self.assertIn("atr_5m_1h", status)
        a5 = status["atr_5m_1h"]
        self.assertEqual(a5["bars"], 2)
        self.assertAlmostEqual(a5["pts"], 8.0, places=2)

    def test_api_atr_5m_endpoint_reads_active_snapshot(self):
        mgr = main.ConnectionManager()
        t0 = datetime(2026, 12, 11, 10, 0, 0, tzinfo=EASTERN)
        mgr.bg_atr_5m.add_bar(84040, 84000, 84020, t0)  # 10 pt
        mgr.bg_atr_5m.add_bar(84020, 84020, 84020, t0 + timedelta(minutes=5))

        with (
            patch.object(main, "manager", mgr),
            patch.object(main, "datetime") as mock_dt,
        ):
            mock_dt.now.return_value = t0 + timedelta(minutes=7)
            res = asyncio.run(main.get_atr_5m_api())

        self.assertTrue(res["success"])
        self.assertEqual(res["bars"], 1)
        self.assertAlmostEqual(res["pts"], 10.0, places=2)


if __name__ == "__main__":
    unittest.main()
