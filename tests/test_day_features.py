"""Unit tests for day_features IB / ATR session summaries."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import day_features as df


EASTERN = ZoneInfo("America/New_York")


def _ts(day: str, hour: int, minute: int, second: int = 0) -> int:
    dt = datetime(
        int(day[:4]),
        int(day[5:7]),
        int(day[8:10]),
        hour,
        minute,
        second,
        tzinfo=EASTERN,
    )
    utc = dt.astimezone(df.UTC)
    elapsed = utc - datetime(1970, 1, 1, tzinfo=df.UTC)
    return (
        elapsed.days * 86_400 * 10_000_000
        + elapsed.seconds * 10_000_000
        + elapsed.microseconds * 10
    )


class DayFeaturesCoreTests(unittest.TestCase):
    def test_ib_range_and_break_both(self):
        # Prices in quarter-ticks. IB 10000–10100; post breaks both sides.
        minutes = np.asarray(
            [
                9 * 60 + 30,
                9 * 60 + 45,
                10 * 60 + 15,
                10 * 60 + 30,
                11 * 60,
                12 * 60,
                15 * 60,
            ],
            dtype=np.int32,
        )
        # last path: high=low=close
        close = np.asarray(
            [10040, 10100, 10000, 10050, 10150, 9900, 10080],
            dtype=np.float64,
        )
        feat = df.features_from_rth_arrays(
            day="2026-06-16",
            source="test",
            high=close,
            low=close,
            close=close,
            minute_of_day=minutes,
        )
        self.assertIsNotNone(feat)
        assert feat is not None
        self.assertEqual(feat["ib_high_pts"], 2525.0)  # 10100/4
        self.assertEqual(feat["ib_low_pts"], 2500.0)  # 10000/4
        self.assertEqual(feat["ib_range_pts"], 25.0)
        self.assertEqual(feat["ib_break"], "both")
        self.assertEqual(feat["ib_broke_high"], 1)
        self.assertEqual(feat["ib_broke_low"], 1)

    def test_ib_break_none_when_inside(self):
        minutes = np.asarray(
            [9 * 60 + 30, 10 * 60, 11 * 60, 14 * 60],
            dtype=np.int32,
        )
        close = np.asarray([10000, 10040, 10020, 10010], dtype=np.float64)
        feat = df.features_from_rth_arrays(
            day="2026-06-16",
            source="test",
            high=close,
            low=close,
            close=close,
            minute_of_day=minutes,
        )
        assert feat is not None
        self.assertEqual(feat["ib_break"], "none")
        self.assertEqual(feat["day_range_pts"], 10.0)

    def test_ohlc_ib_uses_bar_extremes(self):
        minutes = np.asarray([9 * 60 + 30, 11 * 60], dtype=np.int32)
        high = np.asarray([10100, 10050], dtype=np.float64)
        low = np.asarray([9950, 10000], dtype=np.float64)
        close = np.asarray([10000, 10020], dtype=np.float64)
        feat = df.features_from_rth_arrays(
            day="2026-06-16",
            source="test",
            high=high,
            low=low,
            close=close,
            minute_of_day=minutes,
        )
        assert feat is not None
        self.assertEqual(feat["ib_high_pts"], 2525.0)
        self.assertEqual(feat["ib_low_pts"], 2487.5)
        self.assertEqual(feat["ib_break"], "none")

    def test_session_npz_roundtrip(self):
        day = "2026-06-16"
        stamps = np.asarray(
            [
                _ts(day, 9, 30),
                _ts(day, 10, 0),
                _ts(day, 11, 0),
                _ts(day, 15, 30),
            ],
            dtype=np.int64,
        )
        last = np.asarray([10000, 10080, 10120, 10040], dtype=np.int32)
        volume = np.ones(4, dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{day}.npz"
            np.savez_compressed(path, ts_100ns=stamps, last=last, volume=volume)
            feat = df.features_from_session_file(path, day=day, source="unit")
        assert feat is not None
        self.assertEqual(feat["ib_break"], "high")
        self.assertEqual(feat["ib_range_pts"], 20.0)
        self.assertEqual(feat["rth_open_pts"], 2500.0)
        self.assertEqual(feat["rth_close_pts"], 2510.0)


if __name__ == "__main__":
    unittest.main()
