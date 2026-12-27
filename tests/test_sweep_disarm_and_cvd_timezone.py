from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_cvd_va import CT, UTC, load_raw_days
from sweep import from_100ns, simulate


def run(prices, *, blocked=(), atr=None, execution_model=0):
    n = len(prices)
    prices = np.asarray(prices, dtype=np.int32)
    entry_ok = np.ones(n, dtype=np.int8)
    for i in blocked:
        entry_ok[i] = 0
    atr_values = np.full(n, 100 if atr is None else 0, dtype=np.int32)
    if atr is not None:
        atr_values[:] = atr
    trades, _ = simulate(
        np.arange(n, dtype=np.int64) * 10_000_000,
        prices,
        np.full(n, 1000, dtype=np.int32),
        np.full(n, 1200, dtype=np.int32),
        np.full(n, 800, dtype=np.int32),
        np.zeros(n, dtype=np.int64),
        0, 10**15, 10**15, execution_model,
        240, 1, 160,
        False, False, 320,
        0, False, 0,
        atr_values, 0.0 if atr is None else 0.75, 60, 400,
        0, 0, 1, entry_ok,
        0, 0,
        50, 50,
    )
    return trades


class SweepDisarmTests(unittest.TestCase):
    def test_first_cross_enters(self):
        long_trades = run([1050, 950, 800, 810])
        short_trades = run([950, 1050, 1200, 1190])
        self.assertEqual(len(long_trades), 1)
        self.assertEqual(int(long_trades[0][2]), 1)
        self.assertEqual(len(short_trades), 1)
        self.assertEqual(int(short_trades[0][2]), -1)

    def test_blocked_exit_prevents_retest_until_fresh_cross(self):
        cases = [
            ([1050, 950, 790, 790, 950, 800], [1050, 950, 800], 1),
            ([950, 1050, 1210, 1210, 1050, 1200], [950, 1050, 1200], -1),
        ]
        for prices, rearm, direction in cases:
            with self.subTest(direction=direction):
                self.assertEqual(len(run(prices, blocked=(2,))), 0)
                cold = [100] * len(prices)
                cold[2] = 0
                self.assertEqual(len(run(prices, atr=cold)), 0)
                trades = run(prices + rearm, blocked=(2,))
                self.assertEqual(len(trades), 1)
                self.assertEqual(int(trades[0][2]), direction)

    def test_trade_through_touch_disarms(self):
        prices = [1050, 950, 800, 950, 790]
        self.assertEqual(len(run(prices, execution_model=1)), 0)


class CvdTimezoneTests(unittest.TestCase):
    def test_default_utc_and_regular_hours(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ticks.Last.txt"
            # Winter: 09:30 ET = 14:30 UTC. Summer: 09:30 ET = 13:30 UTC.
            stamps = [
                "20260112 142959",
                "20260112 143000",
                "20260112 205959",
                "20260112 210000",
                "20260713 132959",
                "20260713 133000",
                "20260713 195959",
                "20260713 200000",
            ]
            path.write_text(
                "".join(f"{s} 0000000;100;100.25;100.25;1\n" for s in stamps),
                encoding="utf-8",
            )
            days = load_raw_days([path], start=None, end=None)
            self.assertEqual({d: len(v["ts"]) for d, v in days.items()},
                             {"2026-01-12": 2, "2026-07-13": 2})
            first = from_100ns(days["2026-01-12"]["ts"][0])
            self.assertEqual((first.hour, first.minute), (14, 30))

            all_hours = load_raw_days([path], start=None, end=None, rth_only=False)
            self.assertEqual(sum(len(v["ts"]) for v in all_hours.values()), 8)

            central = load_raw_days([path], start=None, end=None, tz=CT, rth_only=False)
            central_first = from_100ns(central["2026-01-12"]["ts"][0])
            self.assertEqual((central_first.hour, central_first.minute), (20, 29))
            utc = load_raw_days([path], start=None, end=None, tz=UTC)
            np.testing.assert_array_equal(utc["2026-07-13"]["ts"], days["2026-07-13"]["ts"])


if __name__ == "__main__":
    unittest.main()
