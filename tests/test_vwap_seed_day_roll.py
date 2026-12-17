"""Regression: live-seeded VWAP/TPO must survive the first on_tick after restart."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import main
from live_tick_store import EASTERN


class VwapSeedDayRollTests(unittest.TestCase):
    def _engine(self, mode: str = "combine_vwap") -> main.KTwoLot60Engine:
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "atr_daily.json"
            hist_path.write_text(
                json.dumps([
                    {"date": f"2026-12-0{i}", "atr_ticks": 400}
                    for i in range(1, 6)
                ]),
                encoding="utf-8",
            )
            man_path = Path(tmp) / "atr_manual.json"
            with (
                patch.object(main, "ATR_HISTORY_PATH", hist_path),
                patch.object(main, "ATR_MANUAL_PATH", man_path),
            ):
                return main.KTwoLot60Engine(strategy_mode=mode)

    def _seed_wide_vwap(self, eng: main.KTwoLot60Engine, day: str = "2026-12-17") -> None:
        """Fold a wide morning range so ±1.5σ band is clearly > a few points."""
        base = datetime(2026, 12, 17, 9, 30, 0, tzinfo=EASTERN)
        for i in range(600):
            # Sweep ~100 pts so std is large after seed
            px = 100_000 + (i % 400)
            eng.vwap.add_tick(px, volume=5, ts=base + timedelta(seconds=i))
            eng.tpo.add_tick(px, base + timedelta(seconds=i))
        eng.session_date = day
        eng._was_inside_vwap = True
        eng.prev_price = 100_200
        eng.mark_price = 100_200
        eng.origin = 1

    def test_first_live_tick_preserves_seeded_vwap_after_session_bind(self):
        eng = self._engine()
        self._seed_wide_vwap(eng)
        samples_before = eng.vwap.samples
        std_before = eng.vwap.std_ticks
        tpo_total_before = eng.tpo.total
        band_before = eng.vwap.band_dist_ticks(1.5)

        self.assertGreater(samples_before, 100)
        self.assertGreater(band_before, 50)  # >> 3pt-style post-wipe bands
        self.assertGreater(tpo_total_before, 100)

        ts = datetime(2026, 12, 17, 11, 9, 5, tzinfo=EASTERN)
        eng.on_tick(100_200, ts, is_rth=True, volume=1)

        self.assertEqual(eng.session_date, "2026-12-17")
        self.assertEqual(eng.vwap.samples, samples_before + 1)
        self.assertGreater(eng.vwap.std_ticks, std_before * 0.9)
        # TPO continues from seed (not reset to a fresh 1-print profile)
        self.assertGreater(eng.tpo.total, tpo_total_before)
        self.assertTrue(eng._was_inside_vwap)
        self.assertGreater(eng.vwap.band_dist_ticks(1.5), 50)

    def test_none_to_today_without_prior_session_does_not_wipe_seed(self):
        """Belt-and-suspenders: even if session_date was left unset, don't wipe."""
        eng = self._engine()
        self._seed_wide_vwap(eng)
        eng.session_date = None
        samples_before = eng.vwap.samples

        ts = datetime(2026, 12, 17, 11, 9, 5, tzinfo=EASTERN)
        eng.on_tick(100_200, ts, is_rth=True, volume=1)

        self.assertEqual(eng.session_date, "2026-12-17")
        self.assertEqual(eng.vwap.samples, samples_before + 1)

    def test_real_day_boundary_still_resets_vwap(self):
        eng = self._engine()
        self._seed_wide_vwap(eng, day="2026-12-16")
        self.assertGreater(eng.vwap.samples, 100)

        ts = datetime(2026, 12, 17, 9, 31, 0, tzinfo=EASTERN)
        eng.on_tick(100_200, ts, is_rth=True, volume=1)

        self.assertEqual(eng.session_date, "2026-12-17")
        self.assertEqual(eng.vwap.samples, 1)
        self.assertFalse(eng._was_inside_vwap)


if __name__ == "__main__":
    unittest.main()
