"""Unit tests for fast/cached trusted_rth_open and prior_session reads."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import main
from live_tick_store import LiveTickStore
from sweep import timestamp_100ns

EASTERN = ZoneInfo("America/New_York")


def _ts(day: str, h: int, m: int, s: int = 0) -> datetime:
    y, mo, d = (int(x) for x in day.split("-"))
    return datetime(y, mo, d, h, m, s, tzinfo=EASTERN)


class TrustedRthOpenTests(unittest.TestCase):
    def setUp(self):
        main._TRUSTED_RTH_OPEN_CACHE.clear()
        main._PRIOR_SESSION_CACHE.clear()

    def tearDown(self):
        main._TRUSTED_RTH_OPEN_CACHE.clear()
        main._PRIOR_SESSION_CACHE.clear()

    def test_incremental_and_cached(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            day = "2026-12-16"
            with patch.object(
                main,
                "day_path",
                side_effect=lambda inst, d: root / inst.lower() / f"{d}.bin",
            ):
                store = LiveTickStore("mnq", root=root)
                try:
                    for sec in range(5):
                        dt = _ts(day, 9, 15, sec)
                        store.append(timestamp_100ns(dt), 105000 + sec, 1, ts=dt)
                    store.flush()
                    self.assertIsNone(main.trusted_rth_open("mnq", day))

                    open_dt = _ts(day, 9, 30, 3)
                    store.append(timestamp_100ns(open_dt), 105472, 2, ts=open_dt)
                    store.flush()
                    self.assertEqual(main.trusted_rth_open("mnq", day), 26368.0)

                    later_dt = _ts(day, 9, 35, 0)
                    store.append(timestamp_100ns(later_dt), 105600, 1, ts=later_dt)
                    store.flush()
                    self.assertEqual(main.trusted_rth_open("mnq", day), 26368.0)
                finally:
                    store.close()

    def test_missed_open_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            day = "2026-12-16"
            with patch.object(
                main,
                "day_path",
                side_effect=lambda inst, d: root / inst.lower() / f"{d}.bin",
            ):
                store = LiveTickStore("mnq", root=root)
                try:
                    dt_pre = _ts(day, 9, 20, 0)
                    dt_late = _ts(day, 9, 32, 0)
                    store.append(timestamp_100ns(dt_pre), 105000, 1, ts=dt_pre)
                    store.append(timestamp_100ns(dt_late), 105400, 1, ts=dt_late)
                    store.flush()
                    self.assertIsNone(main.trusted_rth_open("mnq", day))
                    self.assertIsNone(main.trusted_rth_open("mnq", day))
                finally:
                    store.close()

    def test_detects_file_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            day = "2026-12-16"
            path = root / "mnq" / f"{day}.bin"
            with patch.object(
                main,
                "day_path",
                side_effect=lambda inst, d: root / inst.lower() / f"{d}.bin",
            ):
                store = LiveTickStore("mnq", root=root)
                dt1 = _ts(day, 9, 30, 1)
                store.append(timestamp_100ns(dt1), 105000, 1, ts=dt1)
                store.close()
                self.assertEqual(main.trusted_rth_open("mnq", day), 26250.0)

                path.unlink()
                store2 = LiveTickStore("mnq", root=root)
                dt2 = _ts(day, 9, 30, 2)
                store2.append(timestamp_100ns(dt2), 105200, 1, ts=dt2)
                store2.close()
                self.assertEqual(main.trusted_rth_open("mnq", day), 26300.0)

    def test_prior_session_cache_invalidates_on_write(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "prior_session.json"
            with patch.object(main, "PRIOR_SESSION_PATH", path):
                self.assertIsNone(main._read_prior_session())

                payload1 = {
                    "session_date": "2026-12-15",
                    "source": "close",
                    "vah": 26400.0,
                    "val": 26200.0,
                    "high": 26450.0,
                    "low": 26150.0,
                }
                main._write_prior_session(payload1)
                self.assertEqual(main._read_prior_session(), payload1)
                got = main._read_prior_session()
                self.assertIsNotNone(got)
                got["vah"] = 0.0
                self.assertEqual(main._read_prior_session()["vah"], 26400.0)

                payload2 = {**payload1, "vah": 26500.0}
                main._write_prior_session(payload2)
                self.assertEqual(main._read_prior_session()["vah"], 26500.0)


if __name__ == "__main__":
    unittest.main()
