"""Unit tests for DroidSpy cloud levels parsing (visual overlay)."""

from __future__ import annotations

import unittest

from cloud_levels import (
    extract_payload_from_html,
    family_for_instrument,
    levels_for_family,
    parse_payload,
    select_for_instrument,
)

SAMPLE_PAYLOAD = """ES1!,MES1!:7112.5CW1,7112.5PW1,7122.5CW2,7102.5PW2,7212.75COI1,6862.25POI1,7242.75COI2,6812POI2,7112.5HVN,7162.75HVN+,7082.5HVN-,7112.5C1,7122.5C2,7052.5P1,7062.5P2,7200ESCW,7000ESPW,7100FLIP
NQ1!,MNQ1!:26712.75CW1,26630.5PW1,26671.5CW2,26589.5PW2,26712.75COI1,24657.75POI1,27123.75COI2,25479.75POI2,26712.75HVN,26712.75HVN+,26301.75HVN-,26712.75C1,26589.5C2,26178.5P1,26301.75P2,26800NQCW,26400NQPW,26525FLIP
datadate:12/14/26,(lastupdate-12/14/26 10:27:19)
"""

SAMPLE_HTML = f"""<!DOCTYPE html><html><body>
<textarea id="textbox" readonly>{SAMPLE_PAYLOAD}</textarea>
</body></html>
"""


class CloudLevelsParseTests(unittest.TestCase):
    def test_extract_payload_from_html(self):
        raw = extract_payload_from_html(SAMPLE_HTML)
        self.assertIn("NQ1!,MNQ1!:", raw)
        self.assertIn("datadate:12/14/26", raw)

    def test_parse_payload_nq_and_es(self):
        parsed = parse_payload(SAMPLE_PAYLOAD)
        self.assertEqual(parsed["data_date"], "12/14/26")
        self.assertEqual(parsed["last_update"], "12/14/26 10:27:19")
        self.assertEqual(len(parsed["instruments"]), 2)
        by_fam = {i["family"]: i for i in parsed["instruments"]}
        self.assertEqual(by_fam["nq"]["levels"]["CW1"], 26712.75)
        self.assertEqual(by_fam["nq"]["levels"]["FLIP"], 26525.0)
        self.assertEqual(by_fam["nq"]["levels"]["NQCW"], 26800.0)
        self.assertEqual(by_fam["es"]["levels"]["ESCW"], 7200.0)
        self.assertEqual(by_fam["es"]["levels"]["FLIP"], 7100.0)

    def test_select_for_mnq(self):
        parsed = parse_payload(SAMPLE_PAYLOAD)
        out = select_for_instrument(parsed, "mnq")
        self.assertTrue(out["success"])
        self.assertEqual(out["family"], "nq")
        self.assertTrue(out["visual_only"])
        keys = {row["key"] for row in out["levels"]}
        self.assertIn("CW1", keys)
        self.assertIn("FLIP", keys)
        self.assertNotIn("ESCW", keys)
        cw1 = next(r for r in out["levels"] if r["key"] == "CW1")
        self.assertEqual(cw1["tone"], "call")
        self.assertTrue(cw1["primary"])

    def test_select_for_mes(self):
        parsed = parse_payload(SAMPLE_PAYLOAD)
        out = select_for_instrument(parsed, "mes")
        self.assertEqual(out["family"], "es")
        keys = {row["key"] for row in out["levels"]}
        self.assertIn("ESCW", keys)
        self.assertNotIn("NQCW", keys)

    def test_family_for_instrument(self):
        self.assertEqual(family_for_instrument("MNQ"), "nq")
        self.assertEqual(family_for_instrument("mes"), "es")

    def test_levels_for_family_marks_primary(self):
        parsed = parse_payload(SAMPLE_PAYLOAD)
        rows = levels_for_family(parsed, "nq")
        primary = [r for r in rows if r["primary"]]
        secondary = [r for r in rows if not r["primary"]]
        self.assertTrue(any(r["key"] == "NQCW" for r in primary))
        self.assertTrue(any(r["key"] == "COI1" for r in secondary))


if __name__ == "__main__":
    unittest.main()
