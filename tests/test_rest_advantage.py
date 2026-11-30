"""Pins the bowl-rest grader: side, -110 ROI, and opener CLV."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import rest_advantage as ra  # noqa: E402


class TestGrade(unittest.TestCase):
    def test_more_rested_side_roi_and_clv(self):
        # Home rest edge of +7: home wins by 10 against -3, and the close
        # moved to -6, so CLV is +3.
        # Away rest edge of 10: home wins by 7 against -7, a push, CLV 0.
        # |gap| of 3 is below the cutoff and must not count.
        df = pd.DataFrame({
            "rest_diff": [7.0, -10.0, 3.0],
            "open_line": [-3.0, -7.0, -1.0],
            "close_line": [-6.0, -7.0, -1.0],
            "actual": [10.0, 7.0, 5.0],
        })
        r = ra.grade(df, 7, "open")
        self.assertEqual(r["n"], 2)
        self.assertEqual((r["w"], r["l"], r["p"]), (1, 0, 1))
        # One win, one push: profit 1, risked 1.1 on the decided bet.
        self.assertEqual(r["roi_pct"], round(100 * 1 / 1.1, 2))
        self.assertEqual(r["clv"], 1.5)
        self.assertEqual(r["win_pct"], 100.0)

    def test_thresholds_are_the_declared_grid(self):
        self.assertEqual(ra.THRESHOLDS, (7, 10, 14, 21))
        self.assertEqual(ra.MIN_DEV_N, 30)
        self.assertEqual(ra.DEV, {2019, 2020, 2021, 2022, 2023})
        self.assertEqual(ra.HOLD, {2024, 2025})


if __name__ == "__main__":
    unittest.main()
