from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
import shadow_strategies as shadow
from live_tick_store import EASTERN, LiveTickStore
from strategy_modes import STRATEGY_MODE_ORDER, get_strategy_mode
from topstep_live import DevelopingValueArea


class ShadowStrategyTests(unittest.TestCase):
    day = "2026-12-23"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.atr = self.root / "atr_daily.json"
        self.manual = self.root / "atr_manual.json"
        self.atr.write_text(json.dumps([
            {"date": f"2026-12-{d:02d}", "atr_ticks": 240}
            for d in range(16, 23)
        ]), encoding="utf-8")
        self.saved = shadow.ShadowDay.__new__(shadow.ShadowDay)
        self.saved.m = main
        self.globals = self.saved._save_globals()
        self.patches = [
            patch.object(main, "ATR_HISTORY_PATH", self.atr),
            patch.object(main, "ATR_MANUAL_PATH", self.manual),
            patch.object(main, "ATR_SEED_DIR", self.root / "none"),
            patch.object(main, "CVD_SLOPE_FILTER", False),
            patch.object(main, "CVD_DIV_FILTER", False),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        self.saved._restore_globals(self.globals)
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def ticks(self):
        opened, _ = shadow.session_bounds(self.day)
        stamps, prices, volumes = [], [], []
        for i in range(0, 6 * 3600 + 1800, 5):
            ts = opened + timedelta(seconds=i)
            # Range during the first hour, then trend upward with pullbacks.
            if i < 3600:
                price = 100_000 + int(80 * math.sin(i / 180))
            else:
                price = 100_000 + int((i - 3600) / 12) + int(160 * math.sin(i / 600))
            stamps.append(main.timestamp_100ns(ts))
            prices.append(price)
            volumes.append(2)
        return stamps, prices, volumes

    def test_matches_independent_engines_and_preserves_live_state(self):
        stamps, prices, volumes = self.ticks()
        main.apply_instrument_profile("mnq")
        main.apply_strategy_mode("combine_vwap", size_scale=1, persist=False)
        before = self.saved._save_globals()
        atr_before = self.atr.read_bytes()

        sim = shadow.ShadowDay(main, "mnq", self.day)
        half = len(stamps) // 2
        sim.feed(stamps[:half], prices[:half], volumes[:half])
        sim.feed(stamps[half:], prices[half:], volumes[half:])
        self.assertEqual(before, self.saved._save_globals())

        _, closed = shadow.session_bounds(self.day)
        close_stamp = main.timestamp_100ns(closed)
        sim.feed([close_stamp], [prices[-1]], [1])
        snap = sim.snapshot()
        self.assertTrue(snap["closed"])
        self.assertEqual(before, self.saved._save_globals())
        self.assertEqual(atr_before, self.atr.read_bytes())

        total_trades = 0
        for mode in STRATEGY_MODE_ORDER:
            main.apply_strategy_mode(
                mode,
                size_scale=get_strategy_mode(mode)["default_size_scale"],
                persist=False,
            )
            engine = main.KTwoLot60Engine(strategy_mode=mode)
            engine.session_date = self.day
            engine._save_atr_history = lambda: None
            va = DevelopingValueArea()
            for stamp, price, volume in zip(stamps, prices, volumes):
                ts = main.from_100ns(stamp).astimezone(EASTERN)
                profile = va.add(price, volume)
                if profile:
                    engine.update_profile(*profile, ts=ts)
                engine.on_tick(price, ts, True, volume=volume)
            engine.on_tick(prices[-1], closed, False, volume=1)

            result = snap["results"][mode]
            self.assertEqual(
                result["trade_history"],
                [asdict(t) for t in engine.daily_trades],
                mode,
            )
            self.assertEqual(result["daily_pnl"], engine.daily_realized_cents / 100)
            self.assertEqual(result["position"], "flat")
            total_trades += len(engine.daily_trades)
        self.assertGreater(total_trades, 0)

    def test_ignores_current_and_future_atr(self):
        rows = json.loads(self.atr.read_text(encoding="utf-8"))
        rows += [
            {"date": self.day, "atr_ticks": 999},
            {"date": "2026-12-24", "atr_ticks": 999},
        ]
        self.atr.write_text(json.dumps(rows), encoding="utf-8")
        sim = shadow.ShadowDay(main, "mnq", self.day)
        for engine in sim.engines.values():
            self.assertTrue(all(r["date"] < self.day for r in engine._atr_history))

    def test_selects_latest_recorded_regular_session(self):
        root = self.root / "ticks"

        def add(day, hour, minute=0):
            ts = datetime.fromisoformat(day).replace(
                hour=hour, minute=minute, tzinfo=EASTERN
            )
            store = LiveTickStore("mnq", root=root)
            store.append(main.timestamp_100ns(ts), 100_000, 1, ts=ts)
            store.close()

        add("2026-12-22", 9, 30)
        add("2026-12-23", 10)
        add("2026-12-24", 8)
        now = datetime(2026, 12, 24, 9, 0, tzinfo=EASTERN)
        self.assertEqual(shadow.latest_live_day("mnq", now, root), "2026-12-23")
        add("2026-12-24", 9, 30)
        now = now.replace(hour=9, minute=31)
        self.assertEqual(shadow.latest_live_day("mnq", now, root), "2026-12-24")

    def test_api_returns_only_other_strategies_and_limits_replay(self):
        replay = {
            "id": "run",
            "path": str(self.root / "replay.npz"),
            "date": self.day,
            "instrument": main.INSTRUMENT,
            "index": 42,
        }
        for active in STRATEGY_MODE_ORDER:
            with (
                patch.object(main, "STRATEGY_MODE", active),
                patch.object(main.manager, "mode", "replay"),
                patch.object(main.manager, "shadow_replay", replay),
                patch.object(main.shadow_service, "get") as get,
            ):
                get.return_value = {
                    "state": "running",
                    "results": {
                        mode: {
                            "strategy_mode": mode,
                            "daily_pnl": 10,
                            "state": "running",
                        }
                        for mode in STRATEGY_MODE_ORDER
                    },
                }
                response = main.get_shadow_strategies(view="replay")
                self.assertEqual(
                    [s["strategy_mode"] for s in response["strategies"]],
                    [m for m in STRATEGY_MODE_ORDER if m != active],
                )
                config, control = get.call_args.args
                self.assertEqual(config["source"], "replay")
                self.assertEqual(control["limit"], 42)


class ShadowWorkerTests(unittest.TestCase):
    def wait_for(self, service, config, control, predicate, timeout=30):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = service.get(config, control, modes=("combine_vwap",))
            if last.get("state") == "error":
                self.fail(str(last))
            if predicate(last):
                return last
            time.sleep(0.2)
        self.fail(f"Timed out waiting for shadow worker: {last}")

    def test_replay_worker_follows_replay_progress(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opened, _ = shadow.session_bounds("2026-12-23")
            stamps = np.array([
                main.timestamp_100ns(opened + timedelta(seconds=i))
                for i in range(100)
            ], dtype=np.int64)
            path = root / "replay.npz"
            np.savez(
                path,
                ts_100ns=stamps,
                last=np.full(100, 100_000, dtype=np.int32),
                volume=np.ones(100, dtype=np.int64),
            )
            config = {
                "source": "replay",
                "instrument": "mnq",
                "date": "2026-12-23",
                "path": str(path),
                "run_id": "test",
            }
            service = shadow.ShadowService()
            previous = os.getcwd()
            os.chdir(root)
            try:
                first = self.wait_for(
                    service, config, {"limit": 20},
                    lambda s: s.get("ticks") == 20,
                )
                self.assertEqual(first["state"], "running")
                second = self.wait_for(
                    service, config, {"limit": 100},
                    lambda s: s.get("ticks") == 100,
                )
                self.assertEqual(second["results"]["combine_vwap"]["daily_pnl"], 0)
                procs = [w["proc"] for w in service._workers.values()]
            finally:
                service.stop()
                os.chdir(previous)
            self.assertTrue(all(p.poll() is not None for p in procs))


if __name__ == "__main__":
    unittest.main()
