"""Unit tests for XFA Breakout 1-tick stepping, atr_daily.json priority, same-day manual ATR, and Combine default scale."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import main
from live_tick_store import EASTERN
from strategy_modes import get_strategy_mode, pyramid_add_lots, target_risk_for_mode


class CombineDefaultScaleTests(unittest.TestCase):
    def test_combine_vwap_default_scale_is_2_350_mnq(self):
        cfg = get_strategy_mode("combine_vwap")
        self.assertEqual(cfg["default_size_scale"], 2)
        self.assertEqual(target_risk_for_mode("combine_vwap", "mnq", cfg["default_size_scale"]), 350.0)
        self.assertEqual(target_risk_for_mode("combine_vwap", "mes", cfg["default_size_scale"]), 250.0)


class XfaBreakoutTickTriggerTests(unittest.TestCase):
    def _make_engine_with_tpo_and_vwap(self, direction: int):
        """Construct an engine in xfa_breakout mode with warm ATR5, aligned VWAP slope, and TPO VA."""
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "atr_daily.json"
            hist_path.write_text(
                json.dumps([
                    {"date": f"2026-12-0{i}", "atr_ticks": 200}
                    for i in range(1, 6)
                ]),
                encoding="utf-8",
            )
            man_path = Path(tmp) / "atr_manual.json"
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
            ):
                eng = main.KTwoLot60Engine(strategy_mode="xfa_breakout")
                eng.entries_enabled = True
                eng.entry_window_open = True
                eng.session_date = "2026-12-11"
                return eng

    def test_long_entry_fires_on_1_tick_step_through_vah(self):
        eng = self._make_engine_with_tpo_and_vwap(1)
        # Seed TPO profile with POC=100000, VAL=99800, VAH=100200 (200 ticks = 50pt > 0.5*200)
        eng.tpo.poc = 100000
        eng.tpo.val = 99800
        eng.tpo.vah = 100200
        eng.state = main.State.ARMED_LONG
        eng.origin = 1
        eng.prev_price = 100199

        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)
        # Step 1: exact touch at VAH (100200) must NOT disarm ARMED_LONG
        actions_touch = eng._on_tick_xfa_breakout(
            price=100200,
            ts=ts0,
            prev_vwap_ticks=100050.0,
            prev_vwap_slope=1,
            prev_tpo_poc=100000,
            prev_tpo_vah=100200,
            prev_tpo_val=99800,
        )
        self.assertEqual(actions_touch, [])
        self.assertEqual(eng.state, main.State.ARMED_LONG)

        # Step 2: 1-tick trade-through to VAH + 1 (100201) MUST trigger long entry
        actions_break = eng._on_tick_xfa_breakout(
            price=100201,
            ts=ts0 + timedelta(seconds=1),
            prev_vwap_ticks=100050.0,
            prev_vwap_slope=1,
            prev_tpo_poc=100000,
            prev_tpo_vah=100200,
            prev_tpo_val=99800,
        )
        self.assertEqual(len(actions_break), 1)
        self.assertEqual(actions_break[0]["action"], "enter")
        self.assertEqual(actions_break[0]["direction"], "long")
        self.assertEqual(eng.state, main.State.IN_POSITION)

    def test_short_entry_fires_on_1_tick_step_through_val(self):
        eng = self._make_engine_with_tpo_and_vwap(-1)
        eng.tpo.poc = 100000
        eng.tpo.val = 99800
        eng.tpo.vah = 100200
        eng.state = main.State.ARMED_SHORT
        eng.origin = -1
        eng.prev_price = 99801

        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)
        actions_touch = eng._on_tick_xfa_breakout(
            price=99800,
            ts=ts0,
            prev_vwap_ticks=99950.0,
            prev_vwap_slope=-1,
            prev_tpo_poc=100000,
            prev_tpo_vah=100200,
            prev_tpo_val=99800,
        )
        self.assertEqual(actions_touch, [])
        self.assertEqual(eng.state, main.State.ARMED_SHORT)

        actions_break = eng._on_tick_xfa_breakout(
            price=99799,
            ts=ts0 + timedelta(seconds=1),
            prev_vwap_ticks=99950.0,
            prev_vwap_slope=-1,
            prev_tpo_poc=100000,
            prev_tpo_vah=100200,
            prev_tpo_val=99800,
        )
        self.assertEqual(len(actions_break), 1)
        self.assertEqual(actions_break[0]["action"], "enter")
        self.assertEqual(actions_break[0]["direction"], "short")
        self.assertEqual(eng.state, main.State.IN_POSITION)

    def test_blocked_breakout_strictly_outside_va_still_disarms(self):
        eng = self._make_engine_with_tpo_and_vwap(1)
        eng.tpo.poc = 100000
        eng.tpo.val = 99800
        eng.tpo.vah = 100200
        eng.state = main.State.ARMED_LONG
        eng.origin = 1
        eng.prev_price = 100200

        # VWAP slope misaligned (-1) blocks entry on VAH+1 -> must disarm to FLAT
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)
        actions = eng._on_tick_xfa_breakout(
            price=100201,
            ts=ts0,
            prev_vwap_ticks=100050.0,
            prev_vwap_slope=-1,
            prev_tpo_poc=100000,
            prev_tpo_vah=100200,
            prev_tpo_val=99800,
        )
        self.assertEqual(actions, [])
        self.assertEqual(eng.state, main.State.FLAT)

    def test_pyramid_add_lots_floors_for_strict_house_money(self):
        self.assertEqual(pyramid_add_lots(1, 0.5), 0)
        self.assertEqual(pyramid_add_lots(2, 0.5), 1)
        self.assertEqual(pyramid_add_lots(3, 0.5), 1)
        self.assertEqual(pyramid_add_lots(4, 0.5), 2)
        self.assertEqual(pyramid_add_lots(5, 0.5), 2)

    def test_xfa_pyramid_3_lot_base_adds_1_lot_and_stays_positive_on_floor_stop(self):
        eng = self._make_engine_with_tpo_and_vwap(1)
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)
        # 3-lot long at 100000 with 200-tick stop (50 pt)
        eng.position = main.Position(
            direction=1,
            entry_price=100000,
            entry_time=ts0,
            total_lots_entered=3,
            stop_ticks=200,
            best_price=100000,
            base_qty=3,
            last_broker_stop=99800,
        )
        eng.position.legs[0].open = True
        eng.position.legs[0].qty = 3
        eng.position.legs[0].entry_price = 100000
        eng.position.legs[0].stop = 99800
        eng.position.legs[0].kind = "trail"
        eng.state = main.State.IN_POSITION

        # +1.5R (+300 ticks) before 14:00 ET triggers pyramid of +1 lot (floor(3*0.5))
        actions = eng._manage_xfa_position(100300, ts0 + timedelta(minutes=10), 100050.0)
        pyr_actions = [a for a in actions if a.get("action") == "pyramid_add"]
        self.assertEqual(len(pyr_actions), 1)
        self.assertEqual(pyr_actions[0]["quantity"], 1)
        self.assertEqual(pyr_actions[0]["total_qty"], 4)
        self.assertEqual(pyr_actions[0]["new_stop"], 100100)  # +0.5R floor

        # Stop hit at +0.5R floor (100100): 3*(+100) + 1*(-200) = +100 ticks net positive!
        exits = eng._check_exits(100100, ts0 + timedelta(minutes=15))
        summary = next(a["data"] for a in exits if a.get("action") == "trade_summary")
        self.assertGreater(summary["net_pnl"], 0.0)

    def test_xfa_pyramid_skipped_on_1_lot_base(self):
        eng = self._make_engine_with_tpo_and_vwap(1)
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)
        eng.position = main.Position(
            direction=1,
            entry_price=100000,
            entry_time=ts0,
            total_lots_entered=1,
            stop_ticks=200,
            best_price=100000,
            base_qty=1,
            last_broker_stop=99800,
        )
        eng.position.legs[0].open = True
        eng.position.legs[0].qty = 1
        eng.position.legs[0].entry_price = 100000
        eng.position.legs[0].stop = 99800
        eng.position.legs[0].kind = "trail"
        eng.state = main.State.IN_POSITION

        actions = eng._manage_xfa_position(100300, ts0 + timedelta(minutes=10), 100050.0)
        self.assertFalse(any(a.get("action") == "pyramid_add" for a in actions))
        self.assertFalse(eng.position.legs[1].open)
        self.assertEqual(eng.position.total_lots_entered, 1)


class AtrPriorityAndSameDayManualTests(unittest.TestCase):
    def test_atr_daily_overrides_same_day_manual_atr(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "atr_daily.json"
            man_path = Path(tmp) / "atr_manual.json"
            # 5-day mean = 360 ticks = 90.0 pt
            hist_path.write_text(
                json.dumps([
                    {"date": f"2026-12-0{i}", "atr_ticks": 360}
                    for i in range(1, 6)
                ]),
                encoding="utf-8",
            )
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
                patch.object(main, "ATR_SEED_DIR", Path(tmp) / "no_seed"),
                patch.object(main, "_today_eastern_str", return_value="2026-12-11"),
            ):
                mgr = main.ConnectionManager()
                # Set manual ATR to 55.0 pt for today -> atr_daily (90.0 pt) must still win
                res = mgr.set_atr_lookback(55.0)
                self.assertEqual(res["source"], "history")
                self.assertEqual(res["lookback_pts"], 90.0)
                self.assertEqual(res["manual_pts"], 55.0)
                self.assertEqual(res["manual_date"], "2026-12-11")
                self.assertTrue(res["overridden_by_history"])
                self.assertEqual(main._peek_reference_atr_ticks(), 360)

                # Engine also prefers atr_daily.json over manual
                eng = main.KTwoLot60Engine(strategy_mode="combine_vwap")
                eng.session_date = "2026-12-11"
                self.assertEqual(eng._lookback_atr_ticks(), 360)
                self.assertEqual(eng._atr_source(), "history")
                st = eng.get_status()["atr"]
                self.assertEqual(st["source"], "history")
                self.assertEqual(st["lookback_pts"], 90.0)
                self.assertTrue(st["overridden_by_history"])

    def test_manual_atr_used_only_for_same_day_when_history_missing_and_expires_next_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "atr_daily.json"
            man_path = Path(tmp) / "atr_manual.json"
            # Only 2 sessions in atr_daily.json (< ATR_LOOKBACK_DAYS=5)
            hist_path.write_text(
                json.dumps([
                    {"date": "2026-12-09", "atr_ticks": 360},
                    {"date": "2026-12-10", "atr_ticks": 360},
                ]),
                encoding="utf-8",
            )
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
                patch.object(main, "ATR_SEED_DIR", Path(tmp) / "no_seed"),
                patch.object(main, "_today_eastern_str", return_value="2026-12-11"),
            ):
                mgr = main.ConnectionManager()
                res = mgr.set_atr_lookback(72.5)
                self.assertEqual(res["source"], "manual")
                self.assertEqual(res["lookback_pts"], 72.5)
                self.assertEqual(res["manual_date"], "2026-12-11")
                self.assertFalse(res["overridden_by_history"])
                self.assertEqual(main._peek_reference_atr_ticks(), 290)

                eng = main.KTwoLot60Engine(strategy_mode="combine_vwap")
                eng.session_date = "2026-12-11"
                self.assertEqual(eng._lookback_atr_ticks(), 290)
                self.assertEqual(eng._atr_source(), "manual")

                # Historical replay of another date must NOT inherit today's manual ATR
                eng.session_date = "2026-10-15"
                self.assertIsNone(eng._lookback_atr_ticks())
                self.assertEqual(eng._atr_source(), "none")

            # Next day (2026-12-12): yesterday's manual ATR must expire automatically
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
                patch.object(main, "_today_eastern_str", return_value="2026-12-12"),
            ):
                self.assertIsNone(main._peek_reference_atr_ticks())
                mgr2 = main.ConnectionManager()
                info2 = mgr2.get_atr_lookback()
                self.assertIsNone(info2["manual_pts"])
                self.assertIsNone(info2["lookback_pts"])
                self.assertEqual(info2["source"], "none")

    def test_legacy_undated_manual_atr_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "atr_daily.json"
            man_path = Path(tmp) / "atr_manual.json"
            man_path.write_text(json.dumps({"atr_pts": 55.0}), encoding="utf-8")
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
                patch.object(main, "ATR_SEED_DIR", Path(tmp) / "no_seed"),
                patch.object(main, "_today_eastern_str", return_value="2026-12-11"),
            ):
                self.assertIsNone(main._peek_reference_atr_ticks())
                pts, dt = main._read_manual_atr_entry()
                self.assertIsNone(pts)
                self.assertIsNone(dt)


if __name__ == "__main__":
    unittest.main()
