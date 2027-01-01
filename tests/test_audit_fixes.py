"""Regression tests for overnight audit fixes (2027-01-01)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np

import backtest_va
import day_features
import instruments
import main
import sweep
import swingarm_sim
from config import Settings


EASTERN = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
UTC = timezone.utc


def _ts_et(day: str, hour: int, minute: int, second: int = 0) -> int:
    dt = datetime(
        int(day[:4]),
        int(day[5:7]),
        int(day[8:10]),
        hour,
        minute,
        second,
        tzinfo=EASTERN,
    )
    return main.timestamp_100ns(dt)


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
    utc = dt.astimezone(UTC)
    elapsed = utc - datetime(1970, 1, 1, tzinfo=UTC)
    return (
        elapsed.days * 86_400 * 10_000_000
        + elapsed.seconds * 10_000_000
        + elapsed.microseconds * 10
    )


def _ct_series(
    day: str, start_h: int, start_m: int, prices_pts: list[float], step_s: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    t0 = _ts_ct(day, start_h, start_m, 0)
    stamps = np.asarray(
        [t0 + i * step_s * 10_000_000 for i in range(len(prices_pts))],
        dtype=np.int64,
    )
    lasts = np.asarray([int(round(px / 0.25)) for px in prices_pts], dtype=np.int32)
    return stamps, lasts


class ConfigAndOrderRoutingTests(unittest.TestCase):
    def test_topstep_enable_orders_defaults_false(self):
        with patch.dict("os.environ", {}, clear=True):
            cfg = Settings(_env_file=None)
        self.assertFalse(cfg.topstep_enable_orders)

    def test_env_example_disables_orders_by_default(self):
        env_example = (Path(__file__).resolve().parent.parent / ".env.example").read_text(
            encoding="utf-8"
        )
        self.assertIn("TOPSTEP_ENABLE_ORDERS=false", env_example)
        self.assertNotIn("TOPSTEP_ENABLE_ORDERS=true", env_example)

    def test_startup_log_distinguishes_live_vs_dry_run(self):
        with patch.object(main, "TOPSTEP_ENABLE_ORDERS", True):
            with self.assertLogs(main.logger, level="WARNING") as cm:
                main._log_order_routing_mode("startup")
            self.assertTrue(any("LIVE ORDERS ENABLED" in m for m in cm.output))

        with patch.object(main, "TOPSTEP_ENABLE_ORDERS", False):
            with self.assertLogs(main.logger, level="INFO") as cm:
                main._log_order_routing_mode("startup")
            self.assertTrue(any("Paper/dry-run mode" in m for m in cm.output))

    def test_readme_mes_parameters_match_instruments(self):
        readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(
            encoding="utf-8"
        )
        mes = instruments.get_instrument("mes")
        self.assertEqual(mes["stop_pts"], 12)
        self.assertEqual(mes["push_pts"], 0)
        self.assertIn("stop 12pt ($60/lot), no push", readme)
        self.assertNotIn("stop 24pt ($120), push +10pt", readme)


class MainEngineLedgerAndEmptySessionTests(unittest.TestCase):
    def _make_va_engine(self) -> main.KTwoLot60Engine:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hist_path = Path(tmp.name) / "atr_daily.json"
        man_path = Path(tmp.name) / "atr_manual.json"
        hist_path.write_text(
            json.dumps(
                [{"date": f"2026-12-0{i}", "atr_ticks": 200} for i in range(1, 6)]
            ),
            encoding="utf-8",
        )
        p1 = patch.object(main, "ATR_HISTORY_PATH", hist_path)
        p2 = patch.object(main, "ATR_MANUAL_PATH", man_path)
        p3 = patch.object(main, "LOTS", 2)
        p4 = patch.object(main, "TP1_LOTS", 1)
        p5 = patch.object(main, "STOP_TICKS", 240)
        p6 = patch.object(main, "TP1_TICKS", 150)
        p7 = patch.object(main, "TICK_CENTS", 50)
        p8 = patch.object(main, "COMMISSION_CENTS", 50)
        p9 = patch.object(main, "STOP_SLIP_TICKS", 1)
        p10 = patch.object(main, "MOVE_BE", True)
        p11 = patch.object(main, "OPP_PULL_TICKS", -100)
        for p in (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11):
            p.start()
            self.addCleanup(p.stop)
        eng = main.KTwoLot60Engine(strategy_mode="value_area")
        eng.entries_enabled = True
        eng.entry_window_open = True
        eng.session_date = "2026-12-11"
        eng.profile.poc = 100_000
        eng.profile.val = 99_800
        eng.profile.vah = 100_200
        return eng

    def test_commission_ledger_tp1_then_be_stop_with_slippage(self):
        eng = self._make_va_engine()
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)

        # Enter 2-lot long at 99_800 (TP1 = 0.75 * 200 = 150 ticks -> 99_950)
        act = eng._enter_position(1, 99_800, ts0, 99_800)
        self.assertEqual(act["action"], "enter")
        self.assertEqual(eng.total_commission_cents, 2 * 50)  # $1.00 for 2 lots

        # Leg 0 hits TP1 exactly at 99_950 (unslipped limit) -> BE moves runner stop to 99_800
        exits1 = eng._check_exits(99_950, ts0 + timedelta(minutes=2))
        self.assertTrue(any(a["action"] == "exit" and a["reason"] == "target" for a in exits1))
        self.assertTrue(any(a["action"] == "move_be" for a in exits1))
        self.assertEqual(eng.position.legs[1].stop, 99_800)

        # Runner hits BE stop at 99_800 -> fills at 99_800 - STOP_SLIP_TICKS = 99_799
        exits2 = eng._check_exits(99_800, ts0 + timedelta(minutes=5))
        stop_exit = next(a for a in exits2 if a["action"] == "exit")
        self.assertEqual(stop_exit["reason"], "stop")
        self.assertEqual(stop_exit["price"], 99_799)
        summary = next(a["data"] for a in exits2 if a["action"] == "trade_summary")

        # Gross: leg0 (+150 ticks) + leg1 (-1 tick) = +149 ticks * $0.50 = $74.50
        # Commission: 2 lots * $0.50 = $1.00; Net = $73.50
        self.assertAlmostEqual(summary["gross_pnl"], 74.50)
        self.assertAlmostEqual(summary["commission"], 1.00)
        self.assertAlmostEqual(summary["net_pnl"], 73.50)
        self.assertEqual(eng.daily_realized_cents, 7350)
        self.assertEqual(eng.total_commission_cents, 100)

    def test_gap_through_stop_fills_at_worse_of_stop_and_price_plus_slip(self):
        eng = self._make_va_engine()
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)

        # Long entry at 100_000, stop at 99_760; price gaps to 99_750 -> fill = 99_749
        eng._enter_position(1, 100_000, ts0, 100_000)
        exits = eng._check_exits(99_750, ts0 + timedelta(minutes=1))
        stop_exits = [a for a in exits if a["action"] == "exit"]
        self.assertEqual(len(stop_exits), 2)
        self.assertTrue(all(a["price"] == 99_749 for a in stop_exits))

        # Short entry at 100_000, stop at 100_240; price gaps to 100_255 -> fill = 100_256
        eng._enter_position(-1, 100_000, ts0 + timedelta(minutes=2), 100_000)
        exits_s = eng._check_exits(100_255, ts0 + timedelta(minutes=3))
        stop_exits_s = [a for a in exits_s if a["action"] == "exit"]
        self.assertEqual(len(stop_exits_s), 2)
        self.assertTrue(all(a["price"] == 100_256 for a in stop_exits_s))

    def test_abort_entry_and_pyramid_refund_commission(self):
        eng = self._make_va_engine()
        ts0 = datetime(2026, 12, 11, 10, 30, 0, tzinfo=EASTERN)

        eng._enter_position(1, 100_000, ts0, 100_000)
        self.assertEqual(eng.total_commission_cents, 100)
        eng.abort_unfilled_entry(ts0)
        self.assertEqual(eng.total_commission_cents, 0)
        self.assertIsNone(eng.position)
        self.assertEqual(eng.state, main.State.FLAT)

        # Pyramid add + abort refund
        eng.position = main.Position(
            direction=1,
            entry_price=100_000,
            entry_time=ts0,
            total_lots_entered=3,
            stop_ticks=200,
            best_price=100_000,
            base_qty=2,
            last_broker_stop=99_800,
        )
        eng.position.legs[0].open = True
        eng.position.legs[0].qty = 2
        eng.position.legs[1].open = True
        eng.position.legs[1].kind = "pyramid"
        eng.position.legs[1].qty = 1
        eng.total_commission_cents = 150
        eng.abort_pyramid_add(ts0)
        self.assertEqual(eng.total_commission_cents, 100)
        self.assertEqual(eng.position.total_lots_entered, 2)
        self.assertFalse(eng.position.legs[1].open)

    def test_replay_rejects_empty_and_eth_only_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_path = root / "empty.npz"
            np.savez(
                empty_path,
                ts_100ns=np.empty(0, dtype=np.int64),
                last=np.empty(0, dtype=np.int32),
                volume=np.empty(0, dtype=np.int64),
            )
            eth_path = root / "eth_only.npz"
            np.savez(
                eth_path,
                ts_100ns=np.asarray(
                    [_ts_et("2026-06-16", 8, 0), _ts_et("2026-06-16", 9, 0)],
                    dtype=np.int64,
                ),
                last=np.asarray([100_000, 100_004], dtype=np.int32),
                volume=np.asarray([1, 1], dtype=np.int64),
            )

            mgr = main.ConnectionManager()
            with patch.object(main, "resolve_session_file", return_value=empty_path):
                with self.assertRaisesRegex(RuntimeError, "is empty"):
                    asyncio.run(mgr._replay_data_loop("2026-06-16", speed="max"))

            with patch.object(main, "resolve_session_file", return_value=eth_path):
                with self.assertRaisesRegex(ValueError, "No RTH ticks"):
                    asyncio.run(mgr._replay_data_loop("2026-06-16", speed="max"))


class SwingArmSlippageAndDayRollTests(unittest.TestCase):
    def test_default_slip_ticks_is_one(self):
        self.assertEqual(swingarm_sim.STOP_SLIP_TICKS, 1)
        self.assertEqual(swingarm_sim.SwingArmParams().slip_ticks, 1)
        self.assertEqual(swingarm_sim.PROFILES["live_dash"].slip_ticks, 1)

    def test_seed_and_stop_slippage_python_and_numba_parity(self):
        # Long seed at 20000.0 -> with slip_ticks=1 fills at 20000.25,
        # then drops to 19950.0 -> stop triggers and fills at 19949.75 (vs 19950.0 at slip=0).
        base_kwargs = dict(
            follow_bias=0,
            arm_bars=0,
            atr_max=0,
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            tp_pts=100.0,
            grid_pts=500.0,
            max_lots=1,
            stop_dollars=50.0,  # 25 pts on 1 MNQ lot
            server_stop=500.0,
            soft_cap=5000.0,
            hard_cap=5000.0,
            daily_kill=5000.0,
        )
        prices = [20000.0] * 10 + [19950.0]
        stamps, lasts = _ct_series("2026-06-16", 10, 30, prices, step_s=15)

        for use_numba in (False, True):
            with self.subTest(use_numba=use_numba):
                eng0 = swingarm_sim.SwingArmEngine(
                    swingarm_sim.SwingArmParams(**base_kwargs, slip_ticks=0),
                    use_numba=use_numba,
                )
                eng1 = swingarm_sim.SwingArmEngine(
                    swingarm_sim.SwingArmParams(**base_kwargs, slip_ticks=1),
                    use_numba=use_numba,
                )
                eng0.feed_session("2026-06-16", stamps, lasts)
                eng1.feed_session("2026-06-16", stamps, lasts)

                seed0 = next(f for f in eng0.fills if f.kind == "seed")
                seed1 = next(f for f in eng1.fills if f.kind == "seed")
                stop0 = next(f for f in eng0.fills if f.kind == "stop")
                stop1 = next(f for f in eng1.fills if f.kind == "stop")

                self.assertAlmostEqual(seed0.price, 20000.0)
                self.assertAlmostEqual(seed1.price, 20000.25)
                self.assertAlmostEqual(stop0.price, 19950.0)
                self.assertAlmostEqual(stop1.price, 19949.75)
                # 2 ticks adverse total (1 on seed + 1 on stop) = $1.00 worse P&L
                self.assertAlmostEqual(eng1.equity - eng0.equity, -1.00)

    def test_resting_tp_and_park_remain_unslipped(self):
        # Seed long at 20000.0 (slipped -> 20000.25, TP = 20005.25),
        # park rests at 20000.25 - 8.0 = 19992.25, fills on touch at 19992.25 (unslipped!),
        # then rally through both TPs (19997.25 and 20005.25 — both unslipped!).
        params = swingarm_sim.SwingArmParams(
            follow_bias=0,
            arm_bars=0,
            atr_max=0,
            hl_cooldown=0,
            pivot_cd=0,
            bias_fast=2,
            bias_slow=4,
            bias_slope=1,
            bias_hold=1,
            grid_pts=16.0,
            tp_pts=5.0,
            max_lots=2,
            max_park_dist=100.0,
            stop_dollars=5000.0,
            server_stop=5000.0,
            soft_cap=5000.0,
            hard_cap=5000.0,
            daily_kill=5000.0,
            slip_ticks=1,
        )
        # Establish wide session DH/DL (19950..20050) during the 08:00-10:10 CT
        # no-trade window so subsequent park drop (19991) doesn't trigger hl_lock.
        pre_stamps = np.asarray(
            [_ts_ct("2026-06-16", 10, 5, 0), _ts_ct("2026-06-16", 10, 5, 5)],
            dtype=np.int64,
        )
        pre_lasts = np.asarray(
            [int(round(19950.0 / 0.25)), int(round(20050.0 / 0.25))],
            dtype=np.int32,
        )
        # Step 15s from 10:30 CT:
        # tick 0 seeds @ 20000.0 -> entry 20000.25, tp 20005.25
        # tick 1 places park @ 19992.25 (after 5s cooldown)
        # tick 2 drops below park (19991.0) -> park fills at exact 19992.25 (tp 19997.25)
        # tick 3 rallies above both TPs (20010.0) -> both fill at exact limit prices
        main_stamps, main_lasts = _ct_series(
            "2026-06-16", 10, 30, [20000.0, 20000.0, 19991.0, 20010.0], step_s=15
        )
        stamps = np.concatenate((pre_stamps, main_stamps))
        lasts = np.concatenate((pre_lasts, main_lasts))

        results = []
        for use_numba in (False, True):
            eng = swingarm_sim.SwingArmEngine(params, use_numba=use_numba)
            eng.feed_session("2026-06-16", stamps, lasts)
            results.append(eng)
            seed = next(f for f in eng.fills if f.kind == "seed")
            park = next(f for f in eng.fills if f.kind == "park")
            tps = [f for f in eng.fills if f.kind == "tp"]
            self.assertAlmostEqual(seed.price, 20000.25)
            self.assertAlmostEqual(park.price, 19992.25)
            self.assertEqual(sorted(f.price for f in tps), [19997.25, 20005.25])

        # Exact parity between Python and Numba
        self.assertEqual(results[0].fills, results[1].fills)
        self.assertAlmostEqual(results[0].equity, results[1].equity)

    def test_session_day_id_rolls_at_1700_ct(self):
        before = datetime(2026, 6, 16, 16, 59, 59, tzinfo=CT)
        at_open = datetime(2026, 6, 16, 17, 0, 0, tzinfo=CT)
        self.assertEqual(swingarm_sim.session_day_id(before), date(2026, 6, 16))
        self.assertEqual(swingarm_sim.session_day_id(at_open), date(2026, 6, 17))
        # Backwards-compatible aliases
        self.assertIs(swingarm_sim.session_id_ct, swingarm_sim.session_day_id)
        self.assertIs(swingarm_sim.week_id_ct, swingarm_sim.week_id)
        self.assertEqual(swingarm_sim.week_id(at_open), (2026, 25))


class SweepAndBacktestVaEdgeCaseTests(unittest.TestCase):
    def _run_sweep(self, prices: list[int], *, stop_ticks: int = 100):
        n = len(prices)
        p = np.asarray(prices, dtype=np.int32)
        return sweep.simulate(
            np.arange(n, dtype=np.int64) * 10_000_000,
            p,
            np.full(n, 1000, dtype=np.int32),
            np.full(n, 1200, dtype=np.int32),
            np.full(n, 800, dtype=np.int32),
            np.zeros(n, dtype=np.int64),
            0,
            10**15,
            10**15,
            0,
            stop_ticks,
            1,
            400,
            False,
            False,
            500,
            0,
            False,
            0,
            np.full(n, 100, dtype=np.int32),
            0.0,
            60,
            400,
            0,
            0,
            1,
            np.ones(n, dtype=np.int8),
            0,
            0,
            50,
            50,
        )

    def test_sweep_stop_slippage_direction_and_gap_through(self):
        # Long: crosses POC down (1050->950), enters long at VAL=800 (stop=700),
        # gaps through stop to 690 -> fills at min(700, 690) - 1 = 689
        long_trades, _ = self._run_sweep([1050, 950, 800, 690], stop_ticks=100)
        self.assertEqual(len(long_trades), 1)
        self.assertEqual(int(long_trades[0][2]), 1)
        self.assertEqual(int(long_trades[0][sweep.LEG_P0]), 690 - sweep.STOP_SLIP_TICKS)

        # Short: crosses POC up (950->1050), enters short at VAH=1200 (stop=1300),
        # gaps through stop to 1312 -> fills at max(1300, 1312) + 1 = 1313
        short_trades, _ = self._run_sweep([950, 1050, 1200, 1312], stop_ticks=100)
        self.assertEqual(len(short_trades), 1)
        self.assertEqual(int(short_trades[0][2]), -1)
        self.assertEqual(int(short_trades[0][sweep.LEG_P0]), 1312 + sweep.STOP_SLIP_TICKS)

        # Forced end-of-series close applies STOP_SLIP_TICKS adversely
        eof_trades, _ = self._run_sweep([1050, 950, 800, 810], stop_ticks=100)
        self.assertEqual(int(eof_trades[0][sweep.LEG_P0]), 810 - sweep.STOP_SLIP_TICKS)

    def test_rth_profile_raises_on_empty_and_eth_only(self):
        with self.assertRaises(ValueError):
            sweep.rth_profile_for_session(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        eth_stamps = np.asarray(
            [_ts_et("2026-06-16", 8, 0), _ts_et("2026-06-16", 16, 5)],
            dtype=np.int64,
        )
        with self.assertRaises(ValueError):
            sweep.rth_profile_for_session(
                np.asarray([100_000, 100_004], dtype=np.int32),
                np.asarray([1, 1], dtype=np.int64),
                eth_stamps,
            )

    def test_sweep_and_backtest_va_skip_empty_npz_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess_dir = root / "sessions"
            sess_dir.mkdir()
            np.savez(
                sess_dir / "2026-06-16.npz",
                ts_100ns=np.empty(0, dtype=np.int64),
                last=np.empty(0, dtype=np.int32),
                volume=np.empty(0, dtype=np.int64),
            )
            manifest = {
                "instrument": "mnq",
                "sessions": [
                    {
                        "date_eastern": "2026-06-16",
                        "file": "2026-06-16.npz",
                        "include_in_primary": True,
                        "records": 0,
                    }
                ],
            }
            (sess_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            out_sweep = root / "out_sweep"
            with patch.object(
                sys,
                "argv",
                [
                    "sweep.py",
                    "--sessions",
                    str(sess_dir),
                    "--out",
                    str(out_sweep),
                    "--family",
                    "champion",
                ],
            ):
                sweep.main()  # Should skip empty NPZ cleanly, not raise ValueError

            out_va = root / "out_va"
            with patch.object(
                sys,
                "argv",
                [
                    "backtest_va.py",
                    "--sessions",
                    str(sess_dir),
                    "--out",
                    str(out_va),
                ],
            ):
                backtest_va.main()  # Should skip empty NPZ cleanly


class ParquetRowGroupBoundsTests(unittest.TestCase):
    @staticmethod
    def _fake_pf(min_val, max_val):
        stats = SimpleNamespace(min=min_val, max=max_val)
        col = SimpleNamespace(statistics=stats)
        rg = SimpleNamespace(column=lambda idx: col)
        meta = SimpleNamespace(row_group=lambda idx: rg)
        return SimpleNamespace(metadata=meta)

    def test_naive_stats_return_none_none_to_skip_pruning(self):
        pf = self._fake_pf(
            datetime(2026, 6, 16, 9, 30, 0),  # naive!
            datetime(2026, 6, 16, 16, 0, 0),
        )
        self.assertEqual(day_features._parquet_rg_day_bounds(pf, 0), (None, None))

    def test_tz_aware_utc_stats_convert_to_eastern_day_bounds(self):
        # 2026-06-17 01:00 UTC is still 2026-06-16 21:00 EDT!
        pf = self._fake_pf(
            datetime(2026, 6, 16, 13, 30, 0, tzinfo=UTC),
            datetime(2026, 6, 17, 1, 0, 0, tzinfo=UTC),
        )
        self.assertEqual(
            day_features._parquet_rg_day_bounds(pf, 0),
            (20260616, 20260616),
        )


if __name__ == "__main__":
    unittest.main()
